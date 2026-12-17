# Windows x64 releases

[Windows release workflow](https://github.com/spgsroot/Censor-Studio/actions/workflows/release.yml) · [Downloads](https://github.com/spgsroot/Censor-Studio/releases)

## Build without publishing

In **Actions → Windows release → Run workflow**, select a branch. This runs the tests, builds the GUI and CLI, exercises CPU mosaic detection and packages the Windows runtime. Download the `windows-x64` artifact within seven days. Manual runs never publish, even if a tag is selected.

The `windows-2025` builder uses the checked-in `Cargo.lock`, Rust nightly `2026-10-06`, LLVM, 64-bit Python 3.11+ and Visual Studio's x64 redistributables. No GPU, account tokens, personal Koharu installation or model files are needed for the build. The separate publish job alone has `contents: write`.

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

The packager fetches the Koharu diffusion CUDA archive and NVIDIA cuBLAS Windows wheel, verifies SHA-256 **before extraction**, and reads only three named DLLs. It does not install the wheel. The Visual C++ DLLs come from the installed MSVC redistributable directory. For an offline build omit `--fetch-runtime` and use `--diffusion`, `--cuda` and `--crt` if the defaults do not apply. If the Cargo target directory differs, supply `--bin-dir`. When upgrading a runtime, verify the upstream release and hashes, ABI, licensing and `licenses/` notices together.

## Publish a stable version

1. Update `[workspace.package].version` in `Cargo.toml` and refresh `Cargo.lock`. Commit and push the reviewed changes to `main`.
2. Test the build manually if needed. From the release commit push a **new** stable tag matching the workspace version, for example:

   ```powershell
   git tag -a v0.2.0 -m 'Censor Studio v0.2.0'
   git push origin v0.2.0
   ```

3. The tag job runs the same build. The publisher checks the SHA-256 file and creates a release with GitHub-generated notes, `Censor-Studio-win64.zip` and `Censor-Studio-win64.zip.sha256`. It does not replace an existing release. If a job fails, inspect the logs and rerun the failed job for the same tag. Do not move a released tag.
4. Check the release page and verify the downloaded ZIP against the adjacent checksum. In the directory containing both downloads:

   ```powershell
   $zip = 'Censor-Studio-win64.zip'
   $expected = (Get-Content "$zip.sha256" -Raw).Split(' ')[0]
   if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $expected) { throw 'Checksum mismatch' }
   ```

The packager checks ZIP extraction and DLL loading, not GPU inference. Before announcing a release, extract the entire ZIP, launch the GUI, check `censor.exe status --json` and test the bundled sample. Model downloads and GPU-specific verification are separate from CI.
