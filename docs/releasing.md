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

The Unix archives contain `censor`, `censor-studio`, documentation, examples, the Pi skill and notices. No inference libraries, weights, notarization or installer are included. In a desktop session, verify window creation, file dialogs and detection separately. An X11 smoke test does not exercise Wayland; inspecting Mach-O files does not test the macOS UI.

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

The packager fetches the Koharu diffusion CUDA archive and NVIDIA cuBLAS Windows wheel, verifies SHA-256 **before extraction**, and reads only three named DLLs. It does not install the wheel. The Visual C++ DLLs come from the installed MSVC redistributable directory. For an offline build omit `--fetch-runtime` and use `--diffusion`, `--cuda` and `--crt` if the defaults do not apply. If the Cargo target directory differs, supply `--bin-dir`. When upgrading a runtime, verify the upstream release and hashes, ABI, licensing and `licenses/` notices together.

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

The packager checks ZIP extraction and DLL loading, not GPU inference. Before announcing a release, extract the entire ZIP, launch the GUI, check `censor.exe status --json` and test the bundled sample. Model downloads and GPU-specific verification are separate from CI.
