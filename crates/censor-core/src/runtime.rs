use std::{
    path::{Path, PathBuf},
    sync::OnceLock,
};

/// Candidate torch runtime directory names next to the executable.
fn exe_dir() -> Option<PathBuf> {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
}

fn dir_has_torch_library(dir: &Path) -> bool {
    dir.join(std::env::consts::DLL_PREFIX.to_owned() + "koharu-torch" + std::env::consts::DLL_SUFFIX)
        .is_file()
}

// The generated Unix loader checks the executable directory directly.
// PATH is not a shared-library search path and must not be mutated on Unix.
#[cfg(unix)]
pub fn find_torch_runtime_dir() -> Option<PathBuf> {
    exe_dir().filter(|dir| dir_has_torch_library(dir))
}

/// Finds the koharu-torch native runtime directory on Windows. Order:
/// 1. `CENSOR_TORCH_DIR`
/// 2. directory next to the executable (and `./torch`)
/// 3. any `%LOCALAPPDATA%/koharu/packages/torch/<version>/{cuda,cpu}`
/// 4. `%LOCALAPPDATA%/censor-studio/torch`
#[cfg(windows)]
pub fn find_torch_runtime_dir() -> Option<PathBuf> {
    if let Ok(value) = std::env::var("CENSOR_TORCH_DIR") {
        let path = PathBuf::from(value);
        if dir_has_torch_library(&path) {
            return Some(path);
        }
    }
    if let Some(dir) = exe_dir() {
        for candidate in [dir.clone(), dir.join("torch")] {
            if dir_has_torch_library(&candidate) {
                return Some(candidate);
            }
        }
    }
    let data_local = dirs::data_local_dir();
    if let Some(base) = &data_local {
        let packages = base.join("koharu").join("packages").join("torch");
        if let Ok(entries) = std::fs::read_dir(&packages) {
            let mut versions: Vec<PathBuf> = entries
                .filter_map(|entry| entry.ok().map(|e| e.path()))
                .filter(|path| path.is_dir())
                .collect();
            versions.sort();
            versions.reverse();
            for version in versions {
                for flavor in ["cuda", "cpu", "vulkan", "mps"] {
                    let candidate = version.join(flavor);
                    if dir_has_torch_library(&candidate) {
                        return Some(candidate);
                    }
                }
                if dir_has_torch_library(&version) {
                    return Some(version);
                }
            }
        }
        for relative in [
            "censor-studio/torch",
            "censor-studio/models/torch",
            "koharu/torch",
        ] {
            let candidate = base.join(relative);
            if dir_has_torch_library(&candidate) {
                return Some(candidate);
            }
        }
    }
    if let Some(dir) = exe_dir() {
        for candidate in [dir.join("models/torch"), dir.join("runtime/torch")] {
            if dir_has_torch_library(&candidate) {
                return Some(candidate);
            }
        }
    }
    None
}

#[cfg(unix)]
pub fn prepare_torch_runtime() -> Option<PathBuf> {
    find_torch_runtime_dir()
}

#[cfg(windows)]
static TORCH_RUNTIME: OnceLock<Option<PathBuf>> = OnceLock::new();

/// Makes the koharu-torch native libraries loadable by prepending the runtime
/// directory (and the executable directory) to `PATH`. Must be called before
/// the first `koharu_torch` symbol is used. Safe to call repeatedly.
#[cfg(windows)]
pub fn prepare_torch_runtime() -> Option<PathBuf> {
    TORCH_RUNTIME
        .get_or_init(|| {
            let runtime = find_torch_runtime_dir();
            let mut additions: Vec<PathBuf> = Vec::new();
            if let Some(runtime) = &runtime {
                additions.push(runtime.clone());
            }
            if let Some(dir) = exe_dir() {
                additions.push(dir);
            }
            let current = std::env::var_os("PATH").unwrap_or_default();
            let mut entries: Vec<PathBuf> = additions;
            for entry in std::env::split_paths(&current) {
                if !entries.contains(&entry) {
                    entries.push(entry);
                }
            }
            if let Ok(joined) = std::env::join_paths(entries) {
                // Edition 2024 marks process environment mutation unsafe.
                unsafe {
                    std::env::set_var("PATH", joined);
                }
            }
            #[cfg(windows)]
            if let Some(runtime) = &runtime {
                if !preload_windows_dlls(runtime) {
                    tracing::warn!("koharu-torch.dll could not be loaded; using heuristics");
                    return None;
                }
            }
            if let Some(runtime) = &runtime {
                tracing::info!(path = %runtime.display(), "torch runtime directory");
            } else {
                tracing::warn!(
                    "koharu-torch runtime not found; set CENSOR_TORCH_DIR or install koharu packages"
                );
            }
            runtime
        })
        .clone()
}

#[cfg(windows)]
fn preload_windows_dlls(runtime: &Path) -> bool {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryW(lpLibFileName: *const u16) -> *mut core::ffi::c_void;
    }
    use std::os::windows::ffi::OsStrExt;

    fn load_full(path: &Path) -> bool {
        let wide: Vec<u16> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        !unsafe { LoadLibraryW(wide.as_ptr()) }.is_null()
    }

    fn collect_dlls(dir: &Path, depth: u8, out: &mut Vec<PathBuf>) {
        if depth == 0 {
            return;
        }
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        let mut subdirs = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                subdirs.push(path);
            } else if path
                .extension()
                .and_then(|part| part.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("dll"))
            {
                out.push(path);
            }
        }
        subdirs.sort();
        for subdir in subdirs {
            collect_dlls(&subdir, depth - 1, out);
        }
    }

    // Koharu stores the CUDA runtime (cudart, cublas, cudnn, ...) in sibling
    // `packages/cuda/nvidia-*/...` directories next to `packages/torch/...`.
    // preload them first with their full paths so torch_cuda.dll can resolve
    // its imports, then load torch_cpu/torch_cuda/torch and finally
    // koharu-torch.dll. Several passes tolerate arbitrary dependency order.
    let mut pending = Vec::new();
    if let Some(packages) = runtime
        .ancestors()
        .find(|ancestor| ancestor.file_name().is_some_and(|name| name == "packages"))
    {
        let cuda = packages.join("cuda");
        if cuda.is_dir() {
            collect_dlls(&cuda, 8, &mut pending);
        }
    }
    pending.sort();
    let mut runtime_dlls = Vec::new();
    if exe_dir().as_deref() == Some(runtime) {
        // Do not execute every DLL in the application folder.
        runtime_dlls.push(runtime.join("koharu-torch.dll"));
    } else {
        collect_dlls(runtime, 1, &mut runtime_dlls);
    }
    runtime_dlls.sort_by_key(|path| {
        path.file_name().and_then(|name| name.to_str()) == Some("koharu-torch.dll")
    });
    pending.extend(runtime_dlls);
    loop {
        let mut progressed = false;
        let mut remaining = Vec::new();
        for path in pending {
            if load_full(&path) {
                progressed = true;
            } else {
                remaining.push(path);
            }
        }
        if remaining.is_empty() || !progressed {
            for path in &remaining {
                tracing::warn!(path = %path.display(), "failed to preload torch dependency DLL");
            }
            return !remaining.iter().any(|path| path == &runtime.join("koharu-torch.dll"));
        }
        pending = remaining;
    }
}

#[cfg(unix)]
pub fn find_diffusion_dll() -> Option<PathBuf> {
    let name = std::env::consts::DLL_PREFIX.to_owned() + "stable-diffusion" + std::env::consts::DLL_SUFFIX;
    let library = exe_dir()?.join(name);
    library.is_file().then_some(library)
}

/// Prefer the explicit override, then the portable runtime, then installed caches.
/// Never search the working directory or arbitrary subdirectories of the EXE.
#[cfg(windows)]
pub fn find_diffusion_dll() -> Option<PathBuf> {
    if let Ok(value) = std::env::var("CENSOR_DIFFUSION_DLL") {
        let path = PathBuf::from(value);
        if path.is_file() {
            return Some(path);
        }
    }
    if let Some(dir) = exe_dir() {
        for base in [dir.join("runtime"), dir.clone(), dir.join("models/diffusion")] {
            let dll = base.join("stable-diffusion.dll");
            if dll.is_file() {
                return Some(dll);
            }
        }
    }
    let mut bases: Vec<PathBuf> = Vec::new();
    if let Some(data_local) = dirs::data_local_dir() {
        bases.push(data_local.join("koharu").join("store").join("diffusion"));
        bases.push(data_local.join("koharu").join("packages").join("diffusion"));
        bases.push(
            data_local
                .join("censor-studio")
                .join("models")
                .join("diffusion"),
        );
    }
    for base in bases {
        if let Some(found) = find_named_file_recursive(&base, "stable-diffusion.dll", 0, 5) {
            return Some(found);
        }
    }
    None
}

#[cfg(windows)]
fn find_named_file_recursive(
    dir: &Path,
    name: &str,
    depth: usize,
    max_depth: usize,
) -> Option<PathBuf> {
    if depth > max_depth || !dir.is_dir() {
        return None;
    }
    let direct = dir.join(name);
    if direct.is_file() {
        return Some(direct);
    }
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| path.is_dir())
        .collect();
    entries.sort();
    entries.reverse();
    for entry in entries {
        if let Some(found) = find_named_file_recursive(&entry, name, depth + 1, max_depth) {
            return Some(found);
        }
    }
    None
}

static DIFFUSION_READY: OnceLock<PathBuf> = OnceLock::new();

/// Preloads the CUDA runtime and stable-diffusion.cpp DLL by full path so the
/// generated dynamic loader can find `stable-diffusion.dll` already loaded in
/// the process. Safe to call repeatedly.
pub fn prepare_diffusion_runtime() -> anyhow::Result<PathBuf> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(dll) = DIFFUSION_READY.get() {
        return Ok(dll.clone());
    }
    let dll = find_diffusion_dll().ok_or_else(|| {
        #[cfg(windows)]
        let msg = tr!("Missing stable-diffusion.dll. Extract the entire portable package including runtime.",
            "Не найден stable-diffusion.dll. Распакуйте portable-сборку целиком, включая папку runtime.");
        #[cfg(unix)]
        let msg = tr!("Native diffusion runtime not bundled. Configure the ComfyUI or command backend, or use fill for a preview.",
            "Нативная библиотека не входит в сборку. Настройте ComfyUI или command, либо выберите fill для предпросмотра.");
        anyhow::anyhow!(msg)
    })?;
    #[cfg(windows)]
    preload_diffusion_dll(&dll).map_err(anyhow::Error::msg)?;
    // Do not cache failures: extracting a missing dependency and retrying must work.
    Ok(DIFFUSION_READY.get_or_init(|| dll).clone())
}

#[cfg(windows)]
fn preload_diffusion_dll(dll: &Path) -> Result<(), String> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryExW(path: *const u16, file: *mut core::ffi::c_void, flags: u32) -> *mut core::ffi::c_void;
        fn GetProcAddress(module: *mut core::ffi::c_void, name: *const core::ffi::c_char) -> *mut core::ffi::c_void;
        fn FreeLibrary(module: *mut core::ffi::c_void) -> i32;
    }
    use std::os::windows::ffi::OsStrExt;

    fn load(path: &Path) -> std::io::Result<*mut core::ffi::c_void> {
        let absolute = std::path::absolute(path)?;
        let wide: Vec<_> = absolute.as_os_str().encode_wide().chain([0]).collect();
        // LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | APPLICATION_DIR | SYSTEM32.
        // No process-wide PATH changes or working-directory dependency search.
        let module = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), 0xB00) };
        if module.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        Ok(module)
    }

    let module = load(dll).or_else(|error| {
        // Older Koharu installations keep cuBLAS outside the diffusion directory.
        let Some(base) = dirs::data_local_dir() else { return Err(error) };
        let cuda = base.join("koharu/packages/cuda");
        for name in ["cublasLt64_13.dll", "cublas64_13.dll"] {
            if let Some(path) = find_named_file_recursive(&cuda, name, 0, 8) {
                let _ = load(&path);
            }
        }
        load(dll)
    }).map_err(|error| tf!(
        "Could not load {}: {error}. Extract the entire portable package including runtime and Visual C++ libraries.",
        "Не удалось загрузить {}: {error}. Распакуйте portable-сборку целиком (runtime и библиотеки Visual C++).",
        dll.display()
    ))?;
    for name in [c"sd_ctx_create", c"sd_generate_image", c"sd_ctx_free"] {
        if unsafe { GetProcAddress(module, name.as_ptr()) }.is_null() {
            unsafe { FreeLibrary(module) };
            return Err(tf!("Incompatible {}: missing {name:?}", "Несовместимая версия {}: нет {name:?}", dll.display()));
        }
    }
    // Keep the handle alive for the generated bindings (open_already_loaded).
    Ok(())
}

pub fn onnx_library() -> Option<PathBuf> {
    let path = exe_dir()?.join("runtime").join(std::env::consts::DLL_PREFIX.to_owned()
        + "onnxruntime" + std::env::consts::DLL_SUFFIX);
    path.is_file().then_some(path)
}

pub fn lama_path() -> Option<PathBuf> {
    let path = exe_dir()?.join("models/lama-manga.onnx");
    path.is_file().then_some(path)
}

pub fn is_onnx(path: &Path) -> bool {
    path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("onnx"))
}

/// Explicit selections override the portable detector, then existing TorchScript caches.
pub fn resolve_model_path(configured: Option<&Path>) -> Option<PathBuf> {
    let revision = crate::eromanga_seg::MODEL_REVISION;
    if let Some(path) = configured {
        return resolve_model_candidate(path).or_else(|| {
            tracing::warn!(
                configured = %path.display(),
                "configured eromanga-seg model path not found"
            );
            None
        });
    }
    if let Some(value) = std::env::var_os("CENSOR_EROMANGA_MODEL").filter(|v| !v.is_empty()) {
        return resolve_model_candidate(Path::new(&value));
    }
    if let Some(dir) = exe_dir() {
        let path = dir.join("models/eromanga-seg/model.onnx");
        if path.is_file() {
            return Some(path);
        }
    }
    let mut bases: Vec<PathBuf> = Vec::new();
    if let Some(data_local) = dirs::data_local_dir() {
        bases.push(data_local.join("koharu").join("packages").join("eromanga-seg"));
        bases.push(
            data_local
                .join("censor-studio")
                .join("models")
                .join("eromanga-seg"),
        );
    }
    if let Some(dir) = exe_dir() {
        bases.push(dir.join("models").join("eromanga-seg"));
    }
    bases.push(PathBuf::from("models").join("eromanga-seg"));
    for base in bases {
        let preferred = base.join(revision).join("model.pt");
        if preferred.is_file() {
            return Some(preferred);
        }
        if let Some(found) = find_model_recursive(&base, 0, 4) {
            return Some(found);
        }
    }
    None
}

fn resolve_model_candidate(path: &Path) -> Option<PathBuf> {
    if path.is_file() {
        return Some(path.to_path_buf());
    }
    if path.is_dir() {
        return find_model_recursive(path, 0, 4);
    }
    None
}

fn find_model_recursive(dir: &Path, depth: usize, max_depth: usize) -> Option<PathBuf> {
    if depth > max_depth || !dir.is_dir() {
        return None;
    }
    for name in ["model.onnx", "model.pt"] {
        let direct = dir.join(name);
        if direct.is_file() {
            return Some(direct);
        }
    }
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| path.is_dir())
        .collect();
    entries.sort();
    entries.reverse();
    for entry in entries {
        if let Some(found) = find_model_recursive(&entry, depth + 1, max_depth) {
            return Some(found);
        }
    }
    None
}
