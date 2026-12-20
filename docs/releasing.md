# Desktop releases

[Desktop release workflow](https://github.com/spgsroot/Censor-Studio/actions/workflows/release.yml) · [Downloads](https://github.com/spgsroot/Censor-Studio/releases)

## Build without publishing

In **Actions → Desktop release → Run workflow**, select a branch. Three native builders test the locked workspace, build both binaries and run CPU mosaic detection. Download the artifacts within seven days. Manual runs never publish, even if a tag is selected. Only the tag publisher has `contents: write`.

| Artifact | Runner | Archive | Additional checks |
|---|---|---|---|
| `windows-x64` | `windows-2025` | `Censor-Studio-win64.zip` | Extract ZIP, load bundled DLLs |
| `linux-x64` | `ubuntu-24.04` | `Censor-Studio-linux-x64.tar.gz` | Open an X11 window under Xvfb; run extracted CLI |
| `macos-arm64` | `macos-26` | `Censor-Studio-macos-arm64.tar.gz` | Verify arm64 and linker signatures, list dependencies, run extracted CLI |

All use Rust nightly `2026-10-06`, libclang, Python 3.12 and `Cargo.lock`. CI sets `CARGO_PROFILE_RELEASE_LTO=off` and `CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16` to bound linker memory. No GPU, credentials or model files are required. The Windows builder also uses Visual Studio's x64 redistributables.

On the build host, install the graph exporter dependencies with `python -m pip install numpy==2.5.3 onnx==1.22.0 safetensors==0.8.0` under Python 3.12. End users do not need Python.

### Linux and macOS

On Ubuntu install the packages from **Install Linux GUI and test dependencies** in `.github/workflows/release.yml`. GPUI uses X11 and Wayland. On an Apple Silicon Mac use full Xcode, set `LIBCLANG_PATH="$(xcode-select -p)/Toolchains/XcodeDefault.xctoolchain/usr/lib"` and `MACOSX_DEPLOYMENT_TARGET=13.0` in the environment. Metal shaders compile at runtime. Use a native shell on the target architecture:

```bash
export RUSTUP_TOOLCHAIN=nightly-2026-10-06
rustup toolchain install "$RUSTUP_TOOLCHAIN" --profile minimal
cargo test --workspace --locked
cargo -Ztrim-paths --config 'profile.release.trim-paths="all"' build --release --locked -p censor-app -p censor-cli
python3 -B scripts/eval_mosaic.py --binary target/release/censor
python3 -B scripts/package_unix.py
(cd target/portable && shasum -a 256 -c Censor-Studio-*.tar.gz.sha256)
```

The Unix archives include LaMa Manga and ONNX Runtime (CUDA on Linux x64, Core ML on Apple Silicon, CPU fallback on both), but not native Qwen, Torch, notarization or an installer. Verify file dialogs and window creation separately. An X11 smoke test does not exercise Wayland; inspecting Mach-O files does not test the macOS UI.

### Offline models

Both packagers verify the pinned runtime and model inputs. The exporter replaces the learned tensors in Carve's 512 × 512 graph with Koharu's `mayocream/lama-manga` weights. Only the verified `models/lama-manga.onnx` is distributed. Run `python -B scripts/onnx_assets.py --output target/release` to stage the files beside a development build. Keep `target/onnx-cache` for offline packaging. The extracted CLI must detect a synthetic grid and inpaint it with LaMa Manga before the archive is accepted. Check `onnx_provider` in the output of `inpaint --json` on hardware: `cuda` on supported NVIDIA systems, `coreml` on Apple Silicon, `cpu` for fallback or `--device cpu`.

For a **private** build only, `python scripts/export_eromangaseg_onnx.py --model PATH_TO_MODEL_PT` converts the pinned local Koharu TorchScript model and compares its probability map against ONNX on CPU. The exporter requires PyTorch, ONNX, ONNX Runtime, NumPy and psutil. Pass `--local-detector target/onnx/models/eromanga-seg/model.onnx` to the packager for a separate `-local` archive. Never publish this archive: redistribution rights for these weights have not been established. Public CI rejects that flag.

### Windows

To reproduce locally from a clean checkout in PowerShell:

```powershell
$env:LIBCLANG_PATH = 'C:\Program Files\LLVM\bin'
$env:PATH = "$env:LIBCLANG_PATH;$env:PATH"
$env:RUSTUP_TOOLCHAIN = 'nightly-2026-10-06'
rustup toolchain install $env:RUSTUP_TOOLCHAIN --profile minimal
cargo test --workspace --locked
cargo -Ztrim-paths --config 'profile.release.trim-paths="all"' build --release --locked -p censor-app -p censor-cli
python -B scripts/eval_mosaic.py
python -B scripts/package_windows.py --fetch-runtime
```

The packager fetches the Koharu diffusion archive and NVIDIA wheels, verifies SHA-256 **before extraction**, and copies only listed libraries and notices. It does not install the wheels. The Visual C++ DLLs come from the installed MSVC redistributable directory. For an offline build populate `--onnx-cache`, omit `--fetch-runtime` and use `--diffusion` and `--crt` if the defaults do not apply. If the Cargo target directory differs, supply `--bin-dir`. When upgrading a runtime, verify the upstream release and hashes, ABI, licensing and `licenses/` notices together.

## Publish a stable version

1. Update `[workspace.package].version` in `Cargo.toml` and refresh `Cargo.lock`. Commit and push the reviewed changes to `main`.
2. Test the build manually if needed. From the release commit push a **new** stable tag matching the workspace version, for example:

   ```powershell
   git tag -a v0.3.0 -m 'Censor Studio v0.3.0'
   git push origin v0.3.0
   ```

3. The tag job runs the same matrix. The publisher waits for all three jobs, verifies each SHA-256, then creates a release with all three archives and their adjacent `.sha256` files. It does not replace an existing release. If a job fails, inspect the logs and rerun the failed job for the same tag. Do not move a released tag.
4. Check the release page and verify the downloaded ZIP against the adjacent checksum. In the directory containing both downloads:

   ```powershell
   $zip = 'Censor-Studio-win64.zip'
   $expected = (Get-Content "$zip.sha256" -Raw).Split(' ')[0]
   if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $expected) { throw 'Checksum mismatch' }
   ```

The packager checks ZIP extraction, DLL loading and automatic inference. A CPU-only builder cannot confirm GPU inference. Before announcing a release, extract the ZIP, launch the GUI, check `censor.exe status --json` and test the bundled sample. Verify optional Qwen installation and each accelerator on matching hardware.
