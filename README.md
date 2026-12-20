# Censor Studio

**English** · [Русский](README.ru.md) · [Windows x64](https://github.com/spgsroot/Censor-Studio/releases/latest/download/Censor-Studio-win64.zip) · [Linux x64](https://github.com/spgsroot/Censor-Studio/releases/latest/download/Censor-Studio-linux-x64.tar.gz) · [macOS arm64](https://github.com/spgsroot/Censor-Studio/releases/latest/download/Censor-Studio-macos-arm64.tar.gz) · [Release notes and SHA-256](https://github.com/spgsroot/Censor-Studio/releases/latest)

Find black bars, white strokes and pixelated areas in images, review the mask, then fill the selected areas with a local model. Use the desktop app, the `censor` CLI, or give Pi a folder. Inpainting generates a plausible replacement; it cannot recover the original hidden pixels.

| [Input · 1.png](docs/images/1.png) | [Detection overlay](docs/images/overlay.png) | [Native Qwen result](docs/images/result.png) |
|:---:|:---:|:---:|
| ![Yellow banana covered with black strips](docs/images/1.png) | ![Detected bars highlighted in red](docs/images/overlay.png) | ![Generated banana peel on white](docs/images/result.png) |

## Quick start · Linux x64 and macOS arm64

Download the matching `.tar.gz` above, check its SHA-256, extract it and open a terminal in `Censor-Studio`. Run `./censor-studio` for the GUI, `./censor status --json` for the CLI or `./censor mcp` for stdio. For detection, go to **Media → Files → Detect**. In the Windows examples below replace `censor.exe` with `./censor`.

- **Linux**: built on Ubuntu 24.04, with X11 and Wayland. The GUI needs a desktop session, XKB, fontconfig, a Vulkan or OpenGL driver and a desktop portal for file dialogs. If `libxkbcommon-x11.so.0` is missing on Ubuntu, install `libxkbcommon-x11-0`.
- **Mac**: Apple Silicon only. These are command-line executables, not a notarized `.app`. macOS may require approval in Privacy & Security. Only approve a verified download.
- Both archives include built-in detection and **LaMa Manga**. Keep `models/` and `runtime/` beside the executables. No Torch, Python or separate model download is needed. Native Qwen is not bundled on Unix; `comfyui` and `command` require a separate backend.

## Quick start · Windows x64

1. Extract **all** of `Censor-Studio-win64.zip` and open `censor-studio.exe`. No Rust, Python, Koharu or ComfyUI installation is needed for the portable app. The interface starts in English. Click **Русский** at the right of the tab bar to switch immediately; **English** switches back. The choice is saved in `%APPDATA%\censor-studio\language.txt`.
2. Open **Media**. New configurations use **LaMa Manga** offline. Existing configurations keep their selected backend; choose **Models → Use LaMa** to switch. LaMa Manga fills masked areas from the surrounding image, without prompts.
3. Click **Files…** or **Folder…**, then **Detect**. Check **Overlay** and **Mask**. Disable false positives in **Regions** or use **+ Region** for missed areas. Select a region to adjust its prompt, seed or other settings and click **Apply**.
4. Click **Inpaint**. Compare **Original** and **Result**. For a folder, use **Detect all**, review, then **Inpaint all**. The default destination is next to each original, with `_decensored` added to the filename. Use a fresh folder when experimenting; rerunning the GUI or CLI can replace earlier results.

**Optional Qwen**: **Models → Download and select** checks the NVIDIA driver, GPU and NTFS destination before downloading up to **12.01 GB**. The app loads the context before switching models. Individual jobs can still exceed available memory. [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE): research and evaluation only unless separately licensed.

**Have a model already?** Select **Choose GGUF…** and point to the main ChatR Labs Omni `qwen-image-2.1-step90000-*.gguf` file, not an encoder or projector. The app searches for the LoRA, VAE, Qwen3-VL encoder and mmproj locally and in the Koharu cache. Missing companion files alone can take up to 7.54 GB. This is not a generic GGUF loader.

Qwen downloads start only on request. The default directory is `%LOCALAPPDATA%\censor-studio\models\qwen-2.1`. To resume, keep the `.part` files and select the same directory. The standard pack uses pinned Hugging Face revisions, sizes and SHA-256 digests. Alternate local quantizations get filename, size and header checks only.

## How a page is processed

The [Pi skill](skills/censor-studio/SKILL.md) checks **existing results without regenerating them**. For a new result it reviews the mask first. The diagram shows the default path and the optional repair branch. Direct GUI and CLI runs can overwrite an output.

```mermaid
flowchart TD
    Source["Import one source image"] --> Exists{"Result exists?"}
    Exists -->|Yes| QA{"Approved version and same QA profile?"}
    Exists -->|No| Detect["Reuse annotations or detect bars and mosaics"]
    Detect --> Mask["Review overlay and refine shapes"]
    Mask --> Plan{"Approved edits and a planned window?"}
    Plan -->|No| Skip["Skip generation and report why"]
    Plan -->|Yes| Generate["Inpaint from source and save result"]
    Generate --> QA
    QA -->|Yes| Report
    QA -->|No| Visual["Inspect findings, compare at 1:1 and record verdict"]
    Visual --> Repair{"Confirmed defect and repair requested?"}
    Repair -->|No| Report["Report verdict without rewriting"]
    Repair -->|Yes| Backup["Verify backup before editing"]
    Backup -->|Backup available| Candidate["Correct mask or settings and regenerate"]
    Candidate --> Compare["Repeat checks and compare both versions"]
    Backup -->|Backup failed| Stop["Stop and report failure"]
```

**What actually changes?** The detector finds candidate pixels. Enabled regions and manual shapes define the **effective mask**. Native Qwen redraws a context window from the original; Censor Studio blends only the assigned edits back through this mask. The saved file is checked separately for seams, residual bars and other defects. [See a real 2×2 inspection](docs/artifact-qa.md#worked-example-a-shifted-strip).

## Use Pi with just a folder

With the [skill](skills/censor-studio/SKILL.md) and MCP server installed, the desktop app can stay closed. In Pi, type:

```text
/skill:censor-studio C:\Images\Batch 01
```

Supply an image or a source folder. The agent scans that folder recursively and respects saved edits. To change the mode, put the instruction **before** the path, for example `/skill:censor-studio review results C:\Images\Batch 01`.

| Instruction | What Pi does |
|---|---|
| Path only | Generate missing results, then verify both new and existing files. |
| `detect only` | Run detection on fresh inputs and save annotations. No generation. |
| `review` | Check masks without changing them. |
| `review results` | Audit existing outputs. Report missing files. May write temporary comparison images. |
| `review results, strictly read-only` | No writes, hooks, temporary images or neural workers. Math and visual review only. |
| `auto-fix` | For a confirmed defect, secure the previous version, create a candidate and compare both. The candidate can become the live output. Restoring a version requires separate authorization. |

### One-time setup for Pi with `pi-mcp-adapter`

From the extracted folder or project root, copy the skill to Pi's user skill directory:

```powershell
$skills = "$HOME\.agents\skills"
New-Item -ItemType Directory -Force $skills | Out-Null
Copy-Item -Recurse -Force .\skills\censor-studio $skills
```

Merge this server into **`%USERPROFILE%\.pi\agent\mcp-adapter.json`**. Preserve your other servers and settings. Replace the example path with the absolute path to **`censor.exe`**, not `censor-studio.exe`. A source build puts it in `target/release`.

```json
{
  "mcpServers": {
    "censor-studio": {
      "command": "C:/Apps/Censor-Studio-win64/censor.exe",
      "args": ["mcp"],
      "toolPrefix": "server",
      "lifecycle": "lazy-keep-alive",
      "requestTimeoutMs": 1800000
    }
  }
}
```

Restart Pi. `/mcp-adapter reconnect censor-studio` should report **43 tools and 7 resources**. `/mcp-adapter tools` lists the actual tool names. For skill-only changes, `/reload` is enough. If you change application settings in the GUI, reconnect the stdio server to reload them. The server keeps its own media library in memory until disconnected. It does not share IDs with a running HTTP server.

## Worked example: `1.png`

The [sample](docs/images/1.png) is a 424 × 626 PNG. The black triangle and separate bars were grouped into **one `black_bar` region**, at `(109, 23)` with size `267 × 455`. The red overlay shows which pixels will be edited, not the entire bounding rectangle. This run used Torch plus heuristics, one inpainting window, native Qwen-Image 2.1 Omni, and seed `42`.

![English interface: detected mask and region list](docs/images/overlay-en.png)

Use the following region prompt to reproduce the example:

> Remove all black strips and the black triangle. Restore a single continuous curved ripe yellow banana with natural peel texture on a pure white background. Keep the existing lighting and silhouette.

![English interface: generated result](docs/images/result-en.png)

To try it from PowerShell without changing the sample, run from the project root (use `./censor.exe` in the portable folder):

```powershell
$censor = '.\target\release\censor.exe'
$work = New-Item -ItemType Directory -Path (Join-Path $env:TEMP (New-Guid).ToString())
Copy-Item .\docs\images\1.png $work
$image = Join-Path $work '1.png'
& $censor detect $image --json
& $censor plan $image --json
& $censor inpaint $image --backend native --seed 42 --output-dir $work.FullName --prompt 'Remove all black strips and the black triangle. Restore a single continuous curved ripe yellow banana with natural peel texture on a pure white background. Keep the existing lighting and silhouette.'
```

With default settings the folder now contains:

| File | Purpose |
|---|---|
| `1.png` | Unchanged source copy |
| `1.png.censor.json` | Regions, enabled flags, per-region prompts and settings |
| `1.png.censor-mask.png` | Raw detector mask, not a record of manual edits |
| `1.png.censor-overlay.png` | Red preview of the mask |
| `1_decensored.png` | Generated image, same dimensions as the input |

Results can vary by hardware, model and detection mode. `output.format: "auto"` writes lossless WebP for WebP inputs and PNG otherwise (including JPEG inputs), preserving full processed resolution. Previously saved auto JPEGs are still recognized. Explicit JPEG defaults to quality 100 on fresh installs but is lossy even at 100. Export copies the saved bytes, reusing identical files and numbering conflicts without overwriting them. Do not select `docs/images` as a batch: it also contains screenshots and reference results.

## Detection and generation

**Acceleration** applies to LaMa Manga and optional ONNX detection. The built-in rules still run on CPU. In **Settings → Detector + LaMa**, use `auto` (default), `cpu`, `cuda` or `cuda:N`. CLI: `censor inpaint page.png --device auto --json` reports `onnx_provider`. A failed accelerator falls back to CPU.

- **Windows and Linux x64:** `auto` tries NVIDIA CUDA first. CUDA 13 runtime libraries and cuDNN are bundled. Use a compatible driver and Turing or newer GPU. No CUDA Toolkit installation is needed.
- **Apple Silicon (macOS arm64):** `auto` uses Core ML. macOS schedules supported operations on the GPU, Neural Engine or CPU. Core ML does not guarantee GPU-only execution. Use `--device cpu` to bypass it.

The `lama` backend uses [Koharu's manga checkpoint](https://huggingface.co/mayocream/lama-manga) in a 512 × 512 ONNX graph. Censor Studio retains its own window planner. Review small details at 1:1.

- **Er0mangaSeg** is optional. Public packages use built-in detection without shipping these weights. **Models → Select ONNX detector…** tests a trusted [compatible export](docs/releasing.md) on CPU before saving it. The portable path is `models/eromanga-seg/model.onnx`. An explicit detector path or `CENSOR_EROMANGA_MODEL` takes priority. Existing `.pt` files still require Koharu Torch. A failed selection leaves the built-in rules available.
- **Mosaics:** repeated edges on both axes and flat tile interiors. **Bars:** the built-in detector also looks for intersecting and clipped solid black strokes on textured artwork. Text, patterns and thin linework can still fool it. `confidence` measures mask support, not the probability of censorship. Check the overlay and review pages with no hits.
- **Adaptive mask** keeps the exact outlines of bars and solid rectangular mosaic masks. `--grow` and `--blur` limit the padding of irregular mosaic masks. Pass `--adaptive-mask false` for fixed margins. Manual regions survive redetection; automatic edits transfer only when type and box match exactly.
- **Folder scans** exclude `*.censor-mask.png`, `*.censor-overlay.png`, `_decensored` and configured output suffixes, plus a nested output directory. If a genuine source matches one of these names, open that file explicitly.
- **Inpainting** plans context windows around enabled regions, optionally merges compatible windows, then aligns, tone-matches and composites the result through the mask. `native` uses local Qwen-Image 2.1 via `stable-diffusion.cpp`. `fill` is a quick non-generative preview. `comfyui` uploads the window and mask to a configured service; `command` runs an external program. Use only trusted services, hooks and commands.

The shared configuration is `%APPDATA%\censor-studio\config.json`. To isolate concurrent jobs, start the processes with different absolute `CENSOR_CONFIG_DIR` directories (each uses its own `config.json` and GUI language). Check `output.dir` before importing; a previous job may have set it. Use `CENSOR_REVIEW_DIR` separately for independent QA ledgers. Model locations can also be set via `CENSOR_DIFFUSION_DLL` and `CENSOR_QWEN_MODEL`, `CENSOR_QWEN_LORA`, `CENSOR_QWEN_VAE`, `CENSOR_QWEN_TEXT_ENCODER`, `CENSOR_QWEN_VISION` or `CENSOR_QWEN_MODELS_ROOT`. See the [Russian technical reference](README.ru.md#что-внутри) for advanced options.

## Result quality and version history

Click **Check** for a separate 2×2 comparison: original and effective mask above, result and suspected defects below. **Mask** and **Overlay** follow enabled regions; the detector PNG remains raw. For a manual region, select one strip with some margin, click **Fit strip in box**, then **Apply** and inspect the overlay. Or enter absolute pixel coordinates in **Polygon**, e.g. `[[20,20],[60,20],[20,60]]`. The box follows the vertices. Clear the polygon to return to a rectangle.

- **Before generation:** `refine_region` previews a strip polygon without saving it. Use `get_regions` for page-local IDs such as `R01`, then `update_regions_batch` for up to 128 edits. Omit `bbox` when supplying vertices. Keep separate strips separate; never fill the gaps or outline the object beneath. The GUI starts manual regions disabled. Recheck the overlay and `preview_plan` after the last edit. A non-null `mask_check.blocked_at` identifies an overbroad manual fill that blocks generation. A clear check is not proof of correct masking.
- **After saving:** math checks seams, surviving strokes, mosaic and changes outside the mask without Python. GUI **Check** and MCP `inspect_artifacts` also select installed HADM-L/G for nonempty masks. CLI `inspect` requires `--detectors auto` for this behavior. To disable automatic models, set `CENSOR_QA_AUTO=0` or pass MCP `detectors:[]`. PAL and VST are explicit. No QA weights are downloaded automatically.
- **Before deciding:** use `render_comparison` with a `bbox` for a 1:1 crop. A zero score does not rule out warped contours. Report **passed**, **defective** or **unverified** after visual review.
- **Before repairing:** confirm `version_id` in `list_results`, or use `snapshot_result` before changing legacy annotations. Keep `.censor-versions` private. Use `compare_results` to compare versions and `restore_result` to restore the output **with** its annotations, never the image alone.

**Local repairs without generation:** `sharpen_result` and `import_result_candidate` create inactive versions from verified PNG/WebP history. Even a one-level difference in a single channel outside the original mask is rejected. Compare candidates before any explicit restore. See [examples and limitations](docs/artifact-qa.md#verified-candidates). Check `status.capabilities` on the actual MCP connection; `audit_results` with `mode:"report"` returns a compact read-only summary when `review_report` is available.

**Resume a folder review:** `audit_results` checks up to 64 explicit media IDs and reuses saved checks for unchanged versions. Use `mode:"status"` to resume without running models. `render_review_sheet` shows only native 1:1 before/after pairs of the affected areas with surrounding margin. Read every sheet. Pass the fields of `rows[].record_args` plus your visual decision to `record_review`. `rank_results` orders 2–8 verified versions without selecting or replacing one. `ready_to_report` can include exceptions; only `all_passed` means every supplied result has a passing verdict.

The local ledger in `%LOCALAPPDATA%\censor-studio\reviews` contains detector reports and notes, not images. For strictly read-only work use `mode:"status"` or `inspect_artifacts` with `detectors:[]`, not a new audit. See [QA setup, examples and benchmarks](docs/artifact-qa.md#resumable-folder-review).

## CLI and MCP reference

```powershell
.\censor.exe status --json
.\censor.exe detect 'D:\Pages' --no-model --json
.\censor.exe detect 'D:\Pages' --use-model --grow 12 --blur 4 --json
.\censor.exe overlay 'D:\Pages\1.png' --region-id 0 --out preview.png --json
.\censor.exe inpaint 'D:\Pages\1.png' --backend fill --output-dir D:\Preview
.\censor.exe inspect before.png after.png --mask effective.png --detectors auto --comparison panels.png
.\censor.exe export 'D:\Pages' --dir D:\Export --json
.\censor.exe config path
.\censor.exe mcp
.\censor.exe mcp --http --host 127.0.0.1 --port 17321
```

`mcp` starts stdio and waits for JSON-RPC requests. The alternative HTTP endpoint is `http://127.0.0.1:17321/mcp`; the GUI can start it under **MCP / Hooks**. Keep it on loopback. `server.token` enables bearer authentication. Tools have local file access and can change settings. Do not expose an unauthenticated server to the network.

Start with `status`, then `add_media` with `paths`. `limit` and `offset` page the **response**, not the scan. Follow `next_offset` until null. Always scope `detect_all` and `inpaint_all` with explicit `media_ids`: omitting the list targets the loaded library. Hooks can run commands on events such as `detection.finished` and `inpaint.finished`.

With `status.capabilities.scoped_batch`, use `detect_and_inpaint` in two calls:

1. Send `{"media_ids":["id1","id2"]}` (1–64 unique IDs). This detects fresh pages, saves their masks, preserves prior edits and skips existing outputs. Review each enabled overlay, `rows[].preview.windows` and `mask_check`. Check `zero_hits` for misses.
2. Send `{"media_ids":["id1"],"generate":true,"approvals":[{"media_id":"id1","preview_id":"…"}]}` with the matching `preview.preview_id` for each approved page. Repeat the preview after edits or reconnection. The batch runs locally without hooks or external backends. Reimport and repeat step 1 after interruption. Check `exceptions` and `rows[].audit`: math-only QA is on by default and is not visual approval.

## Build and verify

On Windows x64 install MSVC, LLVM/Clang for bindgen, and Rust nightly. GPUI 0.3 requires nightly. Run from the repository root:

```powershell
$env:LIBCLANG_PATH = 'C:\Program Files\LLVM\bin'
$env:PATH = "$env:LIBCLANG_PATH;$env:PATH"
cargo +nightly-2026-10-06 build --release -p censor-app -p censor-cli
cargo +nightly-2026-10-06 test --workspace
python scripts/eval_mosaic.py --jpeg   # Pillow required for JPEG cases
python scripts/eval_detect.py --dataset-dir D:\Datasets\Tokai
python scripts/eval_detect.py --dataset-dir D:\Datasets\Tokai --model
python scripts/package_windows.py
```

[GitHub Actions](https://github.com/spgsroot/Censor-Studio/actions/workflows/release.yml) builds and tests all three packages on demand. Pushing a matching `vX.Y.Z` tag publishes them with separate SHA-256 files after all jobs pass. See the [release guide](https://github.com/spgsroot/Censor-Studio/blob/main/docs/releasing.md).

The Tokai images are external; the manifest is `docs/workflows/tokai_gt.json`. See [release prerequisites](docs/releasing.md) for the LaMa Manga exporter, trusted VC redistributables and diffusion runtime. The packaging script builds `target/portable/Censor-Studio-win64.zip` and checks extraction, DLL loading and inference. Review redistribution terms before distributing third-party files.

## Credits and licensing

Based on [Koharu](https://github.com/koharu-rs/koharu) and the [spgsroot fork](https://github.com/spgsroot/koharu). The mosaic detector is [MIT licensed](LICENSE-MOSAIC-DETECTOR), © 2025 Takahiro Yano. Project code: MIT OR Apache-2.0. See `vendor/` for component licenses. Model weights and external runtimes have their own terms.
