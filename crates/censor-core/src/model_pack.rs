//! Explicit, resumable first-run installation. No network activity during discovery.
use std::{
    fs,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    time::Duration,
};

use anyhow::{Context, Result, bail, ensure};
use reqwest::{Client, StatusCode, header};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt, BufWriter};

use crate::QwenConfig;

struct Asset {
    key: &'static str,
    label: &'static str,
    repo: &'static str,
    revision: &'static str,
    file: &'static str,
    size: u64,
    sha256: &'static str,
}

const ASSETS: [Asset; 5] = [
    Asset {
        key: "transformer",
        label: "Qwen-Image 2.1",
        repo: "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized",
        revision: "79d823a994650dd1d9ba3222f2950a4cc088570a",
        file: "qwen-image-2.1-step90000-Q4_K_M.gguf",
        size: 4_474_346_272,
        sha256: "05be65dea694885d0e81e783b172e68cf8d6a36a1143f778138df31f0cc81c3d",
    },
    Asset {
        key: "lora",
        label: "Turbo LoRA",
        repo: "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1",
        revision: "63a5339deed64c829baef5600c8c199c64d18a58",
        file: "chatrlabs-omni-turbo-8step-fp32.safetensors",
        size: 671_148_320,
        sha256: "77e8863bed85e7baebd31e242810a708e11071674e42b7c21b0ff9c88cd94b43",
    },
    Asset {
        key: "vae",
        label: "VAE",
        repo: "Comfy-Org/Qwen-Image-2.1",
        revision: "aacf31a6d48e707f352ecba714cee0680da3479b",
        file: "vae/qwen_image_2.1_vae_bf16.safetensors",
        size: 675_509_688,
        sha256: "bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9",
    },
    Asset {
        key: "text_encoder",
        label: "Qwen3-VL 8B",
        repo: "Qwen/Qwen3-VL-8B-Instruct-GGUF",
        revision: "f982a07559d4a2f6c8744d840bf6fccab30eea96",
        file: "Qwen3VL-8B-Instruct-Q4_K_M.gguf",
        size: 5_027_784_800,
        sha256: "67d1659bfe71b89d50b45a4ad1a9e5b997e5bb16ce5da66a6a6167abd569e9e2",
    },
    Asset {
        key: "vision",
        label: "Vision",
        repo: "Qwen/Qwen3-VL-8B-Instruct-GGUF",
        revision: "f982a07559d4a2f6c8744d840bf6fccab30eea96",
        file: "mmproj-Qwen3VL-8B-Instruct-F16.gguf",
        size: 1_159_029_824,
        sha256: "ca524100ebf825c9a870db1c580d03879e0da0ab2541697e2458e64891cf9d38",
    },
];

impl Asset {
    fn name(&self) -> &str {
        self.file.rsplit('/').next().unwrap()
    }
    fn url(&self) -> String {
        format!(
            "https://huggingface.co/{}/resolve/{}/{}",
            self.repo, self.revision, self.file
        )
    }
    fn snapshot(&self, cache: &Path) -> PathBuf {
        cache
            .join(self.repo.replace('/', "--"))
            .join("snapshots")
            .join(self.revision)
            .join(self.file)
    }
}

pub fn default_dir() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("censor-studio/models/qwen-2.1")
}

pub fn validate_selection(path: &Path) -> Result<()> {
    let name = path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_ascii_lowercase();
    ensure!(
        name.starts_with("qwen-image-2.1-step90000-") && name.ends_with(".gguf"),
        tr!("Choose the main Qwen-Image 2.1 Omni model (qwen-image-2.1-step90000-*.gguf), not an encoder or mmproj.",
            "Выберите основную модель Qwen-Image 2.1 Omni (qwen-image-2.1-step90000-*.gguf), не энкодер или mmproj.")
    );
    let mut file = fs::File::open(path)?;
    let mut magic = [0; 4];
    file.read_exact(&mut magic)?;
    ensure!(
        &magic == b"GGUF" && file.metadata()?.len() > 1_000_000_000,
        tr!("Incomplete or invalid GGUF file", "Неполный или некорректный файл GGUF")
    );
    Ok(())
}

#[derive(Clone)]
pub struct Pack {
    files: [PathBuf; 5],
    selected: bool,
    missing: [bool; 5],
    conflict: Option<PathBuf>,
    extra: serde_json::Value,
}

impl Pack {
    pub fn discover(root: &Path, selected: Option<&Path>, config: &QwenConfig) -> Self {
        let empty = serde_json::Map::new();
        let cache =
            crate::qwen_native::models_root(config.comfyui_extra.as_object().unwrap_or(&empty));
        let files = std::array::from_fn(|i| {
            let asset = &ASSETS[i];
            if i == 0
                && let Some(path) = selected
            {
                return path.to_owned();
            }
            let target = root.join(asset.name());
            let sibling = selected.and_then(Path::parent);
            let configured = config
                .comfyui_extra
                .get(asset.key)
                .and_then(|v| v.as_str())
                .map(PathBuf::from);
            [
                sibling.map(|p| p.join(asset.name())),
                sibling.map(|p| p.join(asset.file)),
                Some(target.clone()),
                configured.filter(|p| p.ends_with(asset.name())),
                Some(default_dir().join(asset.name())),
                cache.as_deref().map(|p| asset.snapshot(p)),
            ]
            .into_iter()
            .flatten()
            .find(|p| p.is_file() && p.metadata().is_ok_and(|m| m.len() == asset.size))
            .unwrap_or(target)
        });
        let mut pack = Self::inspect(files, selected.is_some());
        pack.extra = config.comfyui_extra.clone();
        pack
    }

    fn inspect(files: [PathBuf; 5], selected: bool) -> Self {
        let missing = std::array::from_fn(|i| !files[i].is_file());
        let conflict = files.iter().enumerate().find_map(|(i, path)| {
            let alternate = i == 0 && selected && !path.ends_with(ASSETS[0].name());
            let valid = if alternate {
                !missing[i]
            } else {
                path.metadata()
                    .is_ok_and(|m| m.is_file() && m.len() == ASSETS[i].size)
            };
            (!valid && (path.exists() || (selected && i == 0))).then(|| path.clone())
        });
        Self {
            files,
            selected,
            missing,
            conflict,
            extra: serde_json::json!({}),
        }
    }

    pub fn conflict(&self) -> Option<&Path> {
        self.conflict.as_deref()
    }

    pub fn missing_bytes(&self) -> u64 {
        ASSETS
            .iter()
            .zip(self.missing)
            .filter(|(_, missing)| *missing)
            .map(|(a, _)| a.size)
            .sum()
    }

    pub fn model(&self) -> &Path {
        &self.files[0]
    }

    /// Check existing files as well as downloads. A selected alternate quantization
    /// has no pinned digest; leave it untouched and only validate its GGUF header.
    pub async fn install(&self, report: impl Fn(String)) -> Result<()> {
        ensure!(
            self.conflict.is_none(),
            tr!("Check the selected file or change the download folder", "Проверьте выбранный файл или смените папку загрузки")
        );
        let mut extra = self
            .extra
            .as_object()
            .context(tr!("comfyui_extra must be a JSON object", "comfyui_extra должен быть объектом JSON"))?
            .clone();
        for (asset, path) in ASSETS.iter().zip(&self.files) {
            extra.insert(asset.key.into(), serde_json::to_value(path)?);
        }
        #[cfg(windows)]
        {
            report(tr!("Checking NVIDIA driver and GPU…", "Проверка драйвера NVIDIA и видеокарты…").into());
            report(crate::qwen_native::check_install_hardware(&extra)?);
            self.check_space()?;
        }
        report(tr!("Checking Inpaint libraries…", "Проверка библиотек Inpaint…").into());
        crate::runtime::prepare_diffusion_runtime()?;
        let client = Client::builder()
            .https_only(true)
            .connect_timeout(Duration::from_secs(20))
            .read_timeout(Duration::from_secs(90))
            .build()?;
        for (i, (asset, path)) in ASSETS.iter().zip(&self.files).enumerate() {
            let progress = |action: &str, bytes: u64| {
                report(tf!(
                    "{}/5 · {action} {} · {} / {} MB", "{}/5 · {action} {} · {} / {} МБ",
                    i + 1,
                    asset.label,
                    bytes / 1_000_000,
                    asset.size / 1_000_000
                ))
            };
            if i == 0 && self.selected {
                validate_selection(path)?;
                if path.file_name() != Some(asset.name().as_ref()) {
                    continue;
                }
            }
            if path.is_file() {
                ensure!(
                    path.metadata()?.len() == asset.size
                        && hash_file(path, &progress).await? == asset.sha256,
                    tf!("Verification failed for {}. Move the file or choose another folder.",
                        "Файл {} не прошёл проверку. Переместите его или выберите другую папку.", path.display())
                );
            } else {
                ensure!(
                    self.missing[i],
                    tf!("File {} is no longer available. Refresh the list.",
                        "Файл {} больше не доступен. Обновите список.", path.display())
                );
                download(&client, &asset.url(), asset, path, &progress).await
                    .with_context(|| tf!("Could not download {}. Check your connection and disk space, then retry.", "Не удалось скачать {}. Проверьте сеть и место на диске, затем повторите.", asset.label))?;
            }
        }
        report(tr!(
            "Loading Qwen context to verify setup…",
            "Загрузка контекста Qwen для проверки установки…"
        ).into());
        let guard = crate::quality::MODEL_GATE.lock().await;
        tokio::task::spawn_blocking(move || {
            // Keep the gate until native loading ends, even if installation is cancelled.
            let _guard = guard;
            crate::qwen_native::verify_context(&extra)
        })
        .await
        .context(tr!(
            "Qwen setup worker failed. Settings were not changed; retry setup.",
            "Ошибка процесса проверки Qwen. Настройки не изменены; повторите установку."
        ))?
        .context(tr!(
            "Qwen could not initialize with the selected files and settings. Settings were not changed; downloaded files are kept. Check the runtime, device setting and available GPU/RAM memory, then retry.",
            "Не удалось создать контекст Qwen с выбранными файлами и настройками. Настройки не изменены, скачанные файлы сохранены. Проверьте runtime, параметр device и свободную память GPU/ОЗУ, затем повторите."
        ))?;
        Ok(())
    }

    #[cfg(windows)]
    fn check_space(&self) -> Result<()> {
        use std::{collections::BTreeMap, os::windows::ffi::OsStrExt, ptr::null_mut};
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetDiskFreeSpaceExW(
                path: *const u16,
                available: *mut u64,
                total: *mut u64,
                free: *mut u64,
            ) -> i32;
            fn GetVolumePathNameW(path: *const u16, volume: *mut u16, length: u32) -> i32;
            fn GetVolumeInformationW(
                root: *const u16,
                name: *mut u16,
                name_length: u32,
                serial: *mut u32,
                max_component: *mut u32,
                flags: *mut u32,
                filesystem: *mut u16,
                filesystem_length: u32,
            ) -> i32;
        }
        let mut volumes = BTreeMap::<Vec<u16>, (PathBuf, u64)>::new();
        for (i, path) in self.files.iter().enumerate().filter(|(i, _)| self.missing[*i]) {
            let dir = path.parent().context(tr!("Missing model directory", "Нет папки модели"))?;
            fs::create_dir_all(dir).with_context(|| tf!(
                "Could not create {}. Choose another directory.",
                "Не удалось создать {}. Выберите другую папку.", dir.display()
            ))?;
            // Canonicalize first so junctions and mounted volumes are checked at their target.
            let dir = fs::canonicalize(dir)?;
            let wide: Vec<u16> = dir.as_os_str().encode_wide().chain([0]).collect();
            let mut volume = vec![0_u16; 32768];
            ensure!(
                unsafe { GetVolumePathNameW(wide.as_ptr(), volume.as_mut_ptr(), volume.len() as u32) } != 0,
                tf!("Cannot inspect the model disk: {}. Choose another folder.",
                    "Не удалось проверить диск моделей: {}. Выберите другую папку.", std::io::Error::last_os_error())
            );
            volume.truncate(volume.iter().position(|&c| c == 0).unwrap_or(volume.len()) + 1);
            let mut flags = 0;
            let mut filesystem = [0_u16; 32];
            ensure!(
                unsafe {
                    GetVolumeInformationW(
                        volume.as_ptr(), null_mut(), 0, null_mut(), null_mut(),
                        &mut flags, filesystem.as_mut_ptr(), filesystem.len() as u32,
                    )
                } != 0,
                tf!("Cannot inspect the model filesystem: {}. Choose another folder.",
                    "Не удалось проверить файловую систему моделей: {}. Выберите другую папку.", std::io::Error::last_os_error())
            );
            let name = String::from_utf16_lossy(&filesystem[..filesystem.iter().position(|&c| c == 0).unwrap_or(filesystem.len())]);
            ensure!(
                name.eq_ignore_ascii_case("NTFS") && flags & 0x0040_0000 != 0,
                tf!("The model folder uses {name}; downloads require NTFS with hard links. Choose an NTFS folder.",
                    "Папка моделей находится на {name}; для загрузки нужна NTFS с жёсткими ссылками. Выберите папку на NTFS.")
            );
            let entry = volumes.entry(volume).or_insert((dir.clone(), 0));
            let part = dir.join(format!(".censor-{}.part", ASSETS[i].name()));
            let resumed = part.metadata().ok()
                .filter(|m| m.is_file() && m.len() <= ASSETS[i].size && !part.is_symlink())
                .map_or(0, |m| m.len());
            entry.1 += ASSETS[i].size - resumed;

            // Check permissions and real hard-link support before a multi-GB download.
            let probe = tempfile::tempdir_in(&dir).with_context(|| tf!(
                "Cannot write to {}. Choose a writable NTFS folder.",
                "Нет доступа на запись в {}. Выберите доступную папку на NTFS.", dir.display()
            ))?;
            let source = probe.path().join("source");
            fs::write(&source, b"probe")?;
            fs::hard_link(&source, probe.path().join("link")).with_context(|| tf!(
                "Hard links are unavailable in {}. Choose a writable NTFS folder.",
                "Жёсткие ссылки недоступны в {}. Выберите доступную папку на NTFS.", dir.display()
            ))?;
        }
        for (volume, (dir, needed)) in volumes {
            let mut available = 0;
            ensure!(
                unsafe { GetDiskFreeSpaceExW(volume.as_ptr(), &mut available, null_mut(), null_mut()) } != 0,
                tf!("Cannot read free disk space: {}. Choose another folder.",
                    "Не удалось определить свободное место: {}. Выберите другую папку.", std::io::Error::last_os_error())
            );
            ensure!(
                available >= needed,
                tf!("Not enough space in {}: {:.2} GB required, {:.2} GB available. Choose another folder.",
                    "Недостаточно места в {}: нужно {:.2} ГБ, доступно {:.2} ГБ. Выберите другую папку.",
                    dir.display(), needed as f64 / 1e9, available as f64 / 1e9)
            );
        }
        Ok(())
    }

    pub fn apply(&self, config: &mut QwenConfig) -> Result<()> {
        ensure!(
            self.files.iter().all(|p| p.is_file()),
            tr!("Some model files are missing", "Не все файлы модели найдены")
        );
        let extra = config
            .comfyui_extra
            .as_object_mut()
            .context(tr!("comfyui_extra must be a JSON object", "comfyui_extra должен быть объектом JSON"))?;
        for (asset, path) in ASSETS.iter().zip(&self.files) {
            extra.insert(asset.key.into(), serde_json::to_value(path)?);
        }
        config.backend = "native".into();
        Ok(())
    }
}

async fn hash_file(path: &Path, progress: &impl Fn(&str, u64)) -> Result<String> {
    let mut file = tokio::fs::File::open(path).await?;
    let mut buf = vec![0; 2 * 1024 * 1024];
    let mut hash = Sha256::new();
    let mut bytes = 0;
    loop {
        let n = file.read(&mut buf).await?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
        bytes += n as u64;
        if bytes % (32 * 1024 * 1024) == 0 {
            progress(tr!("Verifying", "Проверка"), bytes);
        }
    }
    Ok(format!("{:x}", hash.finalize()))
}

async fn download(
    client: &Client,
    url: &str,
    asset: &Asset,
    path: &Path,
    progress: &impl Fn(&str, u64),
) -> Result<()> {
    let dir = path.parent().context(tr!("Missing model directory", "Нет папки модели"))?;
    fs::create_dir_all(dir)?;
    // A separate advisory lock keeps Windows byte-range locks off the file we hash.
    let lock = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(dir.join(".censor-download.lock"))?;
    lock.try_lock()
        .context(tr!("Download already running in another window", "Загрузка уже запущена в другом окне"))?;
    let part = dir.join(format!(".censor-{}.part", asset.name()));
    ensure!(!part.is_symlink(), tr!("Temporary file is a symlink", "Вместо временного файла найдена ссылка"));
    ensure!(!path.exists(), tf!("File already exists: {}", "Файл уже существует: {}", path.display()));
    let mut file = fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(&part)?;
    let mut pos = file.metadata()?.len();
    if pos > asset.size {
        file.set_len(0)?;
        pos = 0;
    }
    if pos < asset.size {
        progress(tr!("Downloading", "Загрузка"), pos);
        let mut req = client.get(url).header(header::ACCEPT_ENCODING, "identity");
        if pos > 0 {
            req = req.header(header::RANGE, format!("bytes={pos}-"));
        }
        let mut response = req.send().await?.error_for_status()?;
        match response.status() {
            StatusCode::PARTIAL_CONTENT => {
                let expected = format!("bytes {pos}-{}/{}", asset.size - 1, asset.size);
                ensure!(
                    response
                        .headers()
                        .get(header::CONTENT_RANGE)
                        .is_some_and(|r| r == expected.as_str()),
                    tr!("Invalid response range", "Неверный диапазон ответа")
                );
            }
            StatusCode::OK => {
                if pos > 0 {
                    file.set_len(0)?;
                    pos = 0;
                }
            }
            code => bail!("HTTP {code}"),
        }
        ensure!(
            response
                .content_length()
                .is_none_or(|n| n == asset.size - pos),
            tr!("Invalid response size", "Неверный размер ответа")
        );
        file.seek(SeekFrom::Start(pos))?;
        let mut writer =
            BufWriter::with_capacity(1024 * 1024, tokio::fs::File::from_std(file.try_clone()?));
        let mut last = pos;
        while let Some(chunk) = response.chunk().await? {
            pos += chunk.len() as u64;
            ensure!(pos <= asset.size, tr!("File too large", "Слишком большой файл"));
            writer.write_all(&chunk).await?;
            if pos - last >= 4_000_000 {
                progress(tr!("Downloading", "Загрузка"), pos);
                last = pos;
            }
        }
        writer.flush().await?;
        ensure!(pos == asset.size, tr!("Download interrupted", "Загрузка прервана"));
    }
    if hash_file(&part, progress).await? != asset.sha256 {
        file.set_len(0)?;
        bail!(tr!("SHA-256 mismatch. Download again.", "SHA-256 не совпадает. Повторите загрузку."));
    }
    // Publish only verified files, never clobber a user's existing model.
    drop(file);
    fs::hard_link(&part, path)
        .context(tr!("Cannot save the model. Choose an empty NTFS folder.", "Не удалось сохранить модель. Выберите пустую папку на NTFS."))?;
    fs::remove_file(part)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::TcpListener;

    const TEST: Asset = Asset {
        key: "test",
        label: "test",
        repo: "",
        revision: "",
        file: "test.bin",
        size: 3,
        sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    };

    async fn serve(response: &'static str) -> (String, tokio::task::JoinHandle<String>) {
        let server = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/file", server.local_addr().unwrap());
        let task = tokio::spawn(async move {
            let (mut socket, _) = server.accept().await.unwrap();
            let mut buf = vec![0; 4096];
            let n = socket.read(&mut buf).await.unwrap();
            socket.write_all(response.as_bytes()).await.unwrap();
            String::from_utf8_lossy(&buf[..n]).to_ascii_lowercase()
        });
        (url, task)
    }

    #[tokio::test]
    async fn downloads_resume_and_restart_when_server_ignores_range() -> Result<()> {
        let client = Client::builder().no_proxy().build()?;
        for response in [
            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 1-2/3\r\nContent-Length: 2\r\n\r\nbc",
            "HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\nabc",
        ] {
            let dir = tempfile::tempdir()?;
            let path = dir.path().join(TEST.name());
            let part = dir.path().join(".censor-test.bin.part");
            fs::write(&part, b"a")?;
            let (url, task) = serve(response).await;
            download(&client, &url, &TEST, &path, &|_, _| {}).await?;
            assert!(task.await?.contains("range: bytes=1-"));
            assert_eq!(fs::read(path)?, b"abc");
            assert!(!part.exists());
        }
        Ok(())
    }

    #[tokio::test]
    async fn corrupt_data_is_not_published_or_activated() -> Result<()> {
        let client = Client::builder().no_proxy().build()?;
        for response in [
            "HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\nbad",
            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 1-3/4\r\nContent-Length: 3\r\n\r\nabc",
        ] {
            let dir = tempfile::tempdir()?;
            let path = dir.path().join(TEST.name());
            let (url, task) = serve(response).await;
            assert!(
                download(&client, &url, &TEST, &path, &|_, _| {})
                    .await
                    .is_err()
            );
            task.await?;
            assert!(!path.exists());
        }
        Ok(())
    }

    #[test]
    fn selected_pack_preserves_custom_settings_and_resolves_after_restart() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let files = std::array::from_fn(|i| dir.path().join(ASSETS[i].name()));
        let pack = Pack {
            files,
            selected: true,
            missing: [false; 5],
            conflict: None,
            extra: serde_json::json!({"device":"cpu", "mmap":false, "int8":false}),
        };
        let mut config = QwenConfig {
            backend: "command".into(),
            comfyui_extra: serde_json::json!({"device":"cpu"}),
            ..Default::default()
        };
        assert!(pack.apply(&mut config).is_err());
        assert_eq!(config.backend, "command");
        for path in &pack.files {
            fs::write(path, b"test")?;
        }
        assert!(
            Pack::inspect(pack.files.clone(), false)
                .conflict()
                .is_some()
        );
        assert!(validate_selection(&pack.files[0]).is_err());
        assert!(validate_selection(&pack.files[3]).is_err());
        pack.apply(&mut config)?;
        let loaded: QwenConfig = serde_json::from_slice(&serde_json::to_vec(&config)?)?;
        assert_eq!(loaded.backend, "native");
        assert_eq!(loaded.comfyui_extra["device"], "cpu");
        let paths = crate::qwen_native::describe_paths(loaded.comfyui_extra.as_object().unwrap());
        for (asset, file) in ASSETS.iter().zip(pack.files) {
            assert_eq!(paths[asset.key], file.display().to_string());
        }
        Ok(())
    }

    #[test]
    fn discovery_keeps_context_settings_without_changing_config() {
        let config = QwenConfig {
            comfyui_extra: serde_json::json!({"device":"CUDA1", "mmap":false, "int8":false, "vae_tile":256}),
            ..Default::default()
        };
        let before = config.comfyui_extra.clone();
        let pack = Pack::discover(Path::new("no-models"), None, &config);
        assert_eq!(pack.extra, before);
        assert_eq!(config.comfyui_extra, before);
    }

    #[tokio::test]
    async fn invalid_extra_is_rejected_before_hardware_or_downloads() {
        let files = std::array::from_fn(|i| Path::new("no-models").join(ASSETS[i].name()));
        let mut pack = Pack::inspect(files, false);
        pack.extra = serde_json::json!([]);
        let error = pack.install(|_| panic!("must validate extra before setup")).await.unwrap_err();
        assert!(error.to_string().contains("JSON"));
    }

    #[test]
    fn empty_install_and_custom_transformer_have_correct_sizes() {
        let root = Path::new("no-models");
        let files = std::array::from_fn(|i| root.join(ASSETS[i].name()));
        let mut pack = Pack::inspect(files, false);
        assert_eq!(pack.missing_bytes(), 12_007_818_904);
        pack.missing[0] = false;
        assert_eq!(pack.missing_bytes(), 7_533_472_632);
    }

    #[tokio::test]
    #[ignore = "manual smoke check: requires installed Qwen cache and diffusion DLL; no downloads"]
    async fn verify_local_install() -> Result<()> {
        let mut config = QwenConfig::default();
        let pack = Pack::discover(&default_dir(), None, &config);
        assert_eq!(pack.missing_bytes(), 0);
        pack.install(|_| {}).await?;
        pack.apply(&mut config)?;
        Ok(())
    }
}
