# Artifact inspection, snapshots and validation

**Практический выбор:** швы и наружные изменения проверять математикой, для фигур подключать `hadm-l` и при необходимости `hadm-g`. Не складывать разные шкалы. PAL — дополнительная проверка, а не критерий автоматического отказа. Окончательный выбор — по оригиналу и результату в масштабе 1:1. Отсутствие срабатываний не гарантирует качество.

[English workflow](../README.md#how-a-page-is-processed) · [Схема обработки на русском](../README.ru.md#как-обрабатывается-страница)

## Worked example: a shifted strip

This is a real `render_comparison` crop from the [banana example](../README.md#worked-example-1png). We deliberately shifted a horizontal band in a **copy** of the saved result. Follow the left edge of the peel from top to bottom: it jumps to the right, then back. The red boxes locate the joins, not the entire damaged area.

![Top: source and magenta edit mask. Bottom: shifted output and red markings along the two seams.](images/qa-shift.png)

The full-image math score rose from **0.423 to 1.000**. The unchanged mask helps isolate the effect of the shift. A score of 1 is not a probability, and an unmarked area may still be distorted.

To inspect a similar case, call `inspect_artifacts` with the imported `media_id` first. Then call `render_comparison` with the arguments below, replacing the ID and adjusting the crop to surround the finding. Coordinates are absolute source pixels. The example uses math only to avoid rerunning neural checks. Open the file at `comparison.output`.

```json
{
  "media_id": "<media_id>",
  "bbox": {"x": 105, "y": 190, "width": 240, "height": 170},
  "detectors": []
}
```

The crop selects **what to display**, not which pixels to score. To inspect an archived result, pass the same `version_id` to both calls. For strictly read-only review, skip rendering entirely and pass `detectors:[]` to `inspect_artifacts`.

## Reading the report

| Check | How to act |
|---|---|
| `mask_source` and `version_id` | `snapshot` uses a version's saved mask. `current_annotations_unverified` means the current edits may not match the output. Check the entire image, not just the highlighted area. |
| `mask_pixels` | Zero means there is no edit interior to assess. Verify the annotations or recover the matching version before trusting a clean score. |
| `selection.detectors` and `selection.note` | Check which models were selected. `only_one_hadm_file` means just one HADM variant is available. `no_hadm_files`, `empty_mask` and `auto_disabled` explain an empty automatic selection. |
| `complete`, `model_error` and `models` | `complete:true` covers the selected methods only. If a requested model failed, report the gap rather than treating it as a negative finding. |
| `math.findings` and model boxes | The Pi skill takes a closer look at math scores ≥0.8, **any** seam, residual stroke, HADM finding, unexplained outside change or visual suspicion. This is a review rule, not a rejection threshold. |

## Workflow

1. Review the enabled overlay. A manual polygon uses absolute pixel centers within the half-open bbox. For example `{"kind":"manual","bbox":{"x":20,"y":20,"width":50,"height":50},"polygon":[[20,20],[69,20],[20,69]]}`. Use simple non-crossing shapes. An empty array restores the bbox. The GUI accepts JSON coordinates; it is not a freehand drawing tool.
2. Each window reads the original. Alignment/tone exclude the union of enabled edits; only the assigned regions are pasted. Coverage is continuous (0 unchanged, 255 fully replaced), with a conservative one-pixel inward feather on supported manual edges. Extreme black/white values, isolated marks and high-contrast boundaries are protected. The native Qwen reference API still redraws a crop, **not** a mask-conditioned latent. A hard join or a bad interior remains possible. Lossy encoding can also change untouched pixels.
3. The inpaint report includes `artifact_score` from the saved file and `version_id` on successful backup. Check warnings. GUI **Check** / **Проверка** marks the suspected areas in a separate preview. The math score is the largest retained severity, not a probability. Up to 32 boxes indicate added boundary gradients, straight joins, texture/contour breaks, outside changes (mean channel difference >20), possible bars or persistent mosaic. `outside_changed_pixels` is not a bit-exact equality test.
4. Check the original and the **saved output** at native size, especially joins, contours inside the edit, visible bars, anatomy and repeated details. Use the same mask for candidate comparisons where possible. Do not select or regenerate solely from the lowest score.

LaMa mode can restore an exact repeating texture without inference (`texture_windows`). Samples on opposite sides must agree, including with every visible pixel between masked strokes. If every window qualifies, the CLI omits `onnx_provider`. For a regular mosaic it uses the tone of complete, flat cells to adjust the fill.

A seam, possible residual or math score of at least 0.4 triggers one alternative (`retried_windows`). Windows with an aspect ratio of at least 1.5:1 use reflected padding to preserve proportions; others use a mirrored pass. Selection (`selected_retries`) requires a severity drop over 5%, no loss of boundary continuity, compatible sharpness, no outside changes and no newly detected residual where none was present. Without a continuity gain the required drop exceeds 20%. Only the chosen result is saved. This does not approve the result, run external backends twice or change existing versions during audit.

### If a defect is confirmed

In normal or audit mode, report the location and leave the result untouched. With an explicit repair request:

1. Record the matching `version_id` from `list_results`, or run `snapshot_result` **before** editing a legacy result. A new snapshot preserves current annotations but cannot verify that they match the result. Stop if the backup fails.
2. For a missed strip, use `refine_region` on the **source** with a margin. For a shifted join, check the existing mask and window instead of assuming a larger rectangle will help. Recheck `render_overlay` and `preview_plan` after changes.
3. Run `inpaint_media` on that page only. Record the new `version_id` and repeat inspection on the saved file. The new candidate can become the live output.
4. Use `compare_results` with the old `left_id` and new `right_id`. Check both versions at the same coordinates. Keep both IDs and report which file is live. Restore only on explicit authorization; `restore_result` restores the annotations as well. Refresh `get_regions` afterwards.

### Mask editing and residual checks

- `get_regions` returns UUID `id` and `short_id` (`R01`, `R02`, …). Aliases belong to one page and one server process. Removal never renumbers the rest. Refresh after reconnect, reimport or restore. Truncated UUIDs are not aliases.
- `refine_region {media_id,bbox}` is read-only. Include background on all sides. It checks all four edges and returns absolute polygons for isolated dark or white strips. Wide strips do not get an extra margin. If `suggestions` is empty, check `reason`: include the ends for `clipped_component`, select fewer strips for `repeated_pattern`, or review the crop if contrast or geometry is inconclusive. Limit: 4,194,304 pixels. GUI **Fit strip in box** fills the form only for a single suggestion; **Apply** saves it.
- `compact:true` on `get_regions` and `update_regions_batch` omits prompts, settings and vertices. A batch returns only the edited rows; `total_count` and `enabled_count` describe the whole page. If another instance saved changes, reimport that source and review the current regions before rebuilding your edits.
- `add_region` and `update_region` accept a polygon without bbox: width and height are max − min **+ 1**. Explicit boxes must contain every vertex. Empty `patch.polygon` restores the default shape. Use `kind:"manual"` for a new hand-drawn shape. Example `update_regions_batch` arguments (use the actual IDs and coordinates):

```json
{"media_id":"…","edits":[{"region_id":"R02","patch":{"enabled":false}},{"add":{"kind":"manual","polygon":[[20,40],[55,20],[60,28],[25,48]]}}]}
```

All 1–128 edits on a single page are validated in memory before saving once. Duplicate updates are errors. This is not crash-atomic across multiple files. Use one writer and check the enabled overlay.

`residual_dark_stroke` / `residual_white_stroke` flag original elongated components inside the edit with ≥80% matching pixels (mean absolute channel difference ≤20) and high contrast on both sides before and after. `possible_mosaic` now also requires surviving transitions on both axes. Panel rules and thick intentional lines can still trigger; clipped/fragmented features can be missed. Inspect the flagged box at native size, not just the score.

### Resumable folder review

These MCP tools are opt-in. Import first; use **only** the IDs returned for the requested files. Keep the same detector selection across calls. Replace the sample values below with actual IDs. A typical sequence:

```text
audit_results       {"media_ids":["id1","id2"],"mode":"report"}
audit_results       {"media_ids":["id1","id2"],"mode":"status"}
audit_results       {"media_ids":["id1","id2"],"mode":"run"}
audit_results       {"media_ids":["id1"],"mode":"status","details":true}
render_review_sheet {"media_ids":["id1","id2"]}
record_review       {"media_id":"id1","review_id":"from current row","visual_checked":true,"verdict":"defective","note":"At x=160, y=280 the contour jumps at the lower join."}
rank_results        {"media_id":"id1","version_ids":["generated-version-1","generated-version-2"]}
```

- `report` reads the current ledger without writing or starting workers. It returns paths, version IDs, verdicts, notes and warnings instead of full cached reports and review tokens. It covers only the supplied IDs and detector selection. `status` also reads the ledger without starting workers or writing files. `run` (default) checks only uncached verified versions. Both take 1–64 distinct media IDs. Process small batches for neural checks; the server saves each row before continuing. Use `details:true` for the full report on specific rows. `refresh` explicitly invalidates a prior decision and reruns the check; use it after fixing a worker or when a fresh check is requested. Incomplete checks are cached, **not** retried forever. Strictly read-only work: `status` and individual `inspect_artifacts` with `detectors:[]` only.
- `pending` needs a run. `needs_review` has automated evidence, **not** approval. Copy the fields of the current row's `record_args` into `record_review` (not a nested object), then add `verdict`, `visual_checked` and `note`. Never substitute `version_id` for `review_id`. `record_review` requires a current token, nonempty note (≤1000 characters) and a visual check for `passed` or `defective`. Use `unverified` if the review cannot be finished. The token changes after a decision. Empty masks or incomplete checks block decisions. Significant outside changes block `passed`. Missing or ambiguous versions cannot be approved by taking a manual snapshot.
- `ready_to_report` means no `pending` or `needs_review` rows remain in **this batch**, not that all results are good. Report `missing`, `unmatched`, `error`, `incomplete`, `defective` and `unverified` separately. Inspect unmatched legacy files individually and explain mask uncertainty. `all_passed` requires an explicit pass on every supplied ID. Use the import cursor to finish all pages. No tool ends an external agent's goal or authorizes repairs.
- `render_review_sheet` accepts 1–16 distinct verified live results. With `native_review_tiles`, the temporary PNGs at `sheets[].output` show only source and saved result at native 1:1 for every occupied mask tile (no full-source overview panel). Read all sheets. `rows` maps each panel to `media_id`, `version_id`, source `bbox`, `source_rect`, `result_rect` and detail scale. Each tile has up to 48 px surrounding context, with three rows per sheet. More than 128 tiles per request is an error, never silent truncation. Split large batches or inspect the full pair manually. The caller should remove the private temporary sheets after review.
- `rank_results` accepts 2–8 generated or derived version IDs from `list_results`. It caches inspections, lists `excluded` incomplete/empty-mask checks, and sorts the rest by significant outside changes, presence of residual strokes and math score (lower first). Ties keep input order. Neural scores are shown separately. If `same_mask:false`, a candidate may score better by covering less. Compare visually. No automatic restore or verdict.

Auto writes PNG for JPEG sources. If there is no PNG, existing auto JPEGs remain discoverable. After creating a PNG, `list_results.legacy_jpeg` lists the older history separately. To work with that history select JPEG output and reimport. Never restore JPEG bytes over a PNG. A restore also changes shared annotations, so check the output format and back up current edits first.

### Protecting detail before generation

`preview_plan.mask_check.manual_pixels` counts the union of enabled manual shapes and polygon overrides. `blocked_at` is the page if at least half the image is covered, otherwise the first fully covered 12×12 square with luminance standard deviation ≥32 (8-bit), or null. `reason` distinguishes these cases. The engine repeats this check before inference. This heuristic can reject intentional textured fills and miss low-contrast or thin excess coverage. Inspect the enabled overlay: the gaps between strips are not writable. Window rectangles are context, not masks. Existing sidecars are not silently rewritten.

**Synthetic regression check.** On a 400×620 grayscale texture, three 180 px horizontal strips were darkened to 45% intensity. Thicknesses 4, 8 and 14 px were tested with 16 and 66 px gaps, without Torch. With default adaptive settings the nonzero mask outside the exact strips fell from 125,640 to 5,748 pixels across the six fixtures. Both builds covered the same 25,920 strip pixels and both missed the 4 px / 66 px case. This measures excess mask area (including faint rims), not visual quality or recall on real pages. The MCP regression `reject_broad_manual_edit_and_keep_jpeg_gap_exact_in_auto_png` separately checks a blocked broad edit and exact preservation of the 6 px gap with tight manual shapes on a JPEG source.

### Verified candidates

Check `status.server_version`, `status.capabilities.verified_candidates` and the two tool names. A skill update alone does not restart the MCP process. Use only for explicitly authorized repairs.

```text
sharpen_result          {"media_id":"id1","base_version_id":"version1","bbox":{"x":60,"y":45,"width":40,"height":20},"radius":1.0,"amount":0.5}
import_result_candidate {"media_id":"id1","base_version_id":"version1","candidate_path":"C:/Edits/page.png"}
compare_results         {"media_id":"id1","left_id":"version1","right_id":"candidate1"}
```

- Use actual IDs from `list_results`. A candidate has `generated:false` and `derived` with base ID, operation, changed pixel count and bounding box. Manual backups are not eligible parents. Version IDs are opaque: copy the entire ID, including any prefix.
- The source, parent and edit must be opaque 8-bit images; the result history and external edit must be static PNG or WebP. Import accepts an absolute regular file up to 128 MiB. The decoded candidate is re-encoded losslessly in the output format. JPEG output is deliberately unsupported. Every pixel outside the parent's effective mask must match **both** the original and the parent exactly. Never expand a mask to silence this check.
- Sharpening uses Gaussian unsharp masking (sigma 0.5–3 px, amount >0 to 1.5). It clamps to local 3×3 extrema and weights changes by the saved grayscale mask inside the box. It cannot reconstruct missing details. Inspect line width, lettering, texture and halos manually.
- Only the new history entry is written. Saved annotations and mask bytes are inherited; current annotations and output are untouched. Compare using `compare_results` or `render_comparison` with the candidate ID. Only `restore_result` explicitly installs an archived version, including its annotations, and backs up the previous state. Check the effective mask and repeat visual review after restoring. Older servers ignore derived versions; reconnect to the updated executable before using them.

**Local evidence.** `%LOCALAPPDATA%\censor-studio\reviews` (or absolute `CENSOR_REVIEW_DIR`) holds per-version detector reports, current notes, timestamps and lock files. No images are copied into the ledger, but errors and notes can contain private information. Clear it manually while idle to forget reviews. A SHA-256 manifest binds source, output location, saved bytes and effective mask. Only generated snapshots and checked derivatives qualify. Live annotation changes alone do not change the mask that produced the saved output. The QA profile separates automatic selection from explicit detectors and includes the adapter, model digests and worker settings where applicable. Hashing both HADM files on first use can take time. Digests are memoized per process using file size and timestamps; restart after replacing weights or changing Python, and use `refresh` for changes outside this profile. Use one writer. This is a local cache, not a tamper-proof audit trail.

**Contour signals.** `math.detail.sharpness_ratio` compares inside vs outside RMS tangential contrast at the result mask boundary. A drop can indicate smoothing. `continuity_ratio` measures the fraction of strong exterior edges (≥24 mean channel difference) continuing inside with similar signed color steps, allowing one pixel of tangential shift. Higher means more matches. Both can be null when unsupported; neither measures deep-interior quality or changes the score. The seam rules now discount modest retouching of a pre-existing, similarly oriented strong line corroborated by neighbors on both sides. `outside_different_pixels` counts any decoded RGB change outside the mask, unlike `outside_changed_pixels` (mean channel difference >20); lossy encoding can affect both.

### MCP

- `inspect_artifacts {media_id, version_id?, detectors?}`. Math always runs. On MCP QA tools and GUI **Check**, omission selects installed HADM-L/G on nonempty effective masks. This happens at inspection, not automatically on every generation. `status.artifact_qa.files_present` checks file presence only. Read `selection.detectors`, `selection.note` and `models`; `complete` covers selected methods only. Set `CENSOR_QA_AUTO=0` before launch to disable auto-selection, or pass `detectors:[]` for math-only (required for strictly read-only audits). An explicit array of `pal`, `vst`, `hadm-l`, `hadm-g` overrides auto. Missing explicitly selected models are errors (`complete:false`), not clean predictions. Model workers create temporary files but never upload images. See [Reading the report](#reading-the-report) for mask provenance and incomplete results.
- `render_comparison` accepts the same arguments plus optional absolute `bbox`. Read `comparison.output` in the system temp directory. Top row: original / effective mask in magenta. Bottom: actual saved result / suspicious boxes. Explicit crops are 1:1, up to 8,388,608 pixels and 16,384 per edge; huge overviews are downsampled (see `scale`). Diagnostic PNGs contain private pixels and remain until removed. Use `detectors:[]` for extra math-only crops without rerunning neural QA.
- `render_artifact_overlay` accepts the same arguments and creates a separate `qa-….censor-overlay.png` by the source: red math, blue PAL tiles, orange HADM boxes. It never replaces the result.
- `snapshot_result {media_id}` backs up existing output with **current** annotations. Do this before editing legacy files. `list_results {media_id}` shows the IDs. History is in `.censor-versions` beside the output. It includes the output, sidecar, available raw detector mask and overlay, and effective edit mask. It contains private data, grows with use and is not included in normal exports. Back up or prune manually only while idle. Relocating the source/output or changing the source invalidates the association.
- `compare_results {media_id, left_id, right_id?, detectors?}` uses each version's own mask, defaulting on the right to the current file. A negative math delta means less measured risk on the right. Different masks can make the numbers incomparable.
- `restore_result {media_id, version_id}` replaces the result and annotation files, not the original. The return value includes `previous_id` if a recovery copy was made. A recovery version with `has_result:false` restores absence of output. Hashes detect corruption, not a hostile rewrite of the entire archive. Staging and rollback cover ordinary file errors, not a crash or another process writing into the same folder. Use one writer. Do not copy just the image over another version.

### CLI

```powershell
censor.exe inspect before.png after.png --mask effective.png --overlay review.png
censor.exe inspect before.png after.png --mask effective.png --detectors auto --comparison panels.png
censor.exe inspect before.png after.png --mask effective.png --detectors pal,vst,hadm-l,hadm-g
```

This explicit grayscale mask must match the edit and page dimensions. A detector PNG alone is usually wrong after manual edits. Use MCP to resolve stored masks automatically. The CLI prints JSON; a missing requested model returns nonzero with partial results. CLI defaults to math only. Overlay and comparison destinations must not exist.

## Optional neural models

The Windows binaries embed the adapter scripts, **not** Python or checkpoints. Tested with Python 3.12.10, torch 2.11.0+cu128, torchvision 0.26.0+cu128, Pillow 12.3, NumPy 2.5.3, RTX 5070 Ti. Use a matching torch/torchvision installation. Set `CENSOR_QA_PYTHON` to an absolute Python executable if needed, `CENSOR_QA_DEVICE` to `auto`, `cuda`, `mps` (HADM on Apple Silicon) or `cpu`, `CENSOR_QA_MODELS` to an absolute model folder (default `%LOCALAPPDATA%\censor-studio\models\artifacts`). Restart the server after changing the environment. The provided VST archive requires `cuda:0`.

On Apple Silicon the app looks for `~/.local/share/censor-studio/venv/bin/python` before falling back to `python` on PATH. An explicit `CENSOR_QA_PYTHON` takes precedence. Install matching arm64 PyTorch/torchvision wheels, NumPy and Pillow there. In `auto`, HADM selects MPS when available on a Mac, otherwise CPU. Each successful HADM report includes `device`. This is separate from LaMa's ONNX provider: `--device auto` prefers Core ML and caches the compiled LaMa graph under `~/Library/Caches/censor-studio/coreml/<model-sha256>/`. The first load can be slower than CPU; repeated crops in one session avoid startup costs.

Obtain only trusted official files and verify usage rights and SHA-256 before loading. No automatic downloads. PAL4Inpaint has [Adobe non-commercial and redistribution restrictions](https://github.com/owenzlz/PAL4Inpaint/blob/main/LICENSE.txt). Check each other project's terms separately. These files are not included in the ZIP.

| Local name | Official source | SHA-256 of tested file |
|---|---|---|
| `pal.pt` | [PAL4Inpaint TorchScript](https://drive.google.com/file/d/1I5FX4wBPxELjxeJ_H34ugK-ALZq_SPj1/view) | `bca1b627252bfefbd44fbd47be36fdc67ffc0388fcb30059a5ee4e209ffb9e9b` |
| `vst.pt` | [PAL4VST unified TorchScript](https://drive.google.com/file/d/1bGjEKquWa4cZJ6v52NoRfViwKK15U7vd/view) | `81879e89f10175bcdfcda4d7ec173e2c7746514a1f02ca12a837dc6c44e164d2` |
| `HADM-L.pth` | [HADM-L_0249999.pth](https://github.com/wangkaihong/HADM#hadm-pre-trained-weights) | `3a495952778fbb9e67024d1fc48e49a5be55a21a58c608741ccb02c1dfd407f3` |
| `HADM-G.pth` | [HADM-G_0249999.pth](https://github.com/wangkaihong/HADM#hadm-pre-trained-weights) | `0ea87ee8123a30c3c86f95630e3cf7c0f418cca6be62eb87b14a361a5c0a8a71` |

PAL4Inpaint uses RGB logits and argmax (long side capped at 1600); PAL4VST uses its exported binary prediction at 512². Their score is flagged fraction of nonzero mask pixels. Both TorchScript hashes are checked on load. `scripts/hadm.py` is an independent inference path for the official EMA weights using PyTorch and torchvision, not the Detectron2 runtime. It uses `weights_only=True`, mmap and archive size checks (verify hashes separately with `Get-FileHash`); JPEG quality 95, BGR, 1024 long edge, mixed precision transformer projections on CUDA. Exact parity with upstream is unverified. HADM scores are maxima for boxes touching the edit, with a 0.05 proposal cutoff, **not** an acceptance threshold. Within one process, neural QA is serialized with native generation. GPU QA releases the retained Qwen context, so the next native generation can take longer. Separate processes still compete for VRAM. The worker receives the exact decoded QA pixels as private temporary PNGs. MCP launches a worker per inspected image; offline benchmarks reuse each model.

## Comparison

The paired test ranks the known defective result against its clean mate. W/T/L means higher risk for the defect / equal / lower. ROC AUC uses all cross-image comparisons and half credit for ties. Timings are wall seconds for 48 holdout results, not per-image latency; math includes a CLI launch per result, neural models are loaded once per run. Numbers are hardware dependent.

| Detector | Development 22 W/T/L | Holdout 24 W/T/L | Holdout AUC | Holdout seconds |
|---|---:|---:|---:|---:|
| Math | 22/0/0 | 19/4/1 | 0.840 | 1.25 |
| PAL4Inpaint | 6/11/5 | 3/18/3 | 0.498 | 2.42 |
| PAL4VST | 1/20/1 | 0/24/0 | 0.500 | 9.34 |
| HADM-L | 1/21/0 | 0/21/3 | 0.456 | 8.98 |
| HADM-G | 0/22/0 | 0/24/0 | 0.500 | 15.05 |

Development: 18 geometric illustrations plus four edits of two bundled scikit-image photos. Math was adjusted after inspecting this split (initially 13/6/3). Holdout: eight **other** images, three injected defects each (5×3 px shift, +24 tone step, thin interior seam), JPEG quality 90. Math AUC by type: 1.000, 0.688, 0.844. These are small, correlated synthetic tests, not a manga accuracy estimate. On the separate banana example an added shifted strip raised math risk from 0.423 to 1.000. Replaying only the compositing step with the old model pixels reduced mean absolute change in boundary gradient from 0.5534 to 0.0000 RGB levels over 1,990 pairs; no changed pixels outside or changes to the opaque core vs old. That metric says nothing about the interior.

### Strip regression check

In a separate synthetic smoke test, a single dark or light strip was rotated in 15° steps from 0° through 165° on a uniform gray background. `refine_region` returned one suggestion in 24/24 cases. The residual checks flagged 24/24 unchanged strips and 0/24 uniform replacements. These controls test orientation and polarity, not performance on text, overlapping lines or complex artwork.

### Human Artifact Dataset sanity check

First 50 `val_ALL` JPEGs in archive order, not selected by score. 35 positive, 34 local positives, only five global positives; 15 without labeled defects. Whole-image detection; no corresponding before/after masks, so math is not applicable. AUC is per image. Localization is mean IoU on positives: highest-scoring box or full PAL prediction vs union of annotated boxes. This is **not** the official AP benchmark.

| Detector | Any AUC | Local AUC | Global AUC | Local IoU | Global IoU |
|---|---:|---:|---:|---:|---:|
| HADM-L | 0.930 | 0.958 | 0.622 | 0.339 | 0.044 |
| HADM-G | 0.676 | 0.684 | 0.773 | 0.068 | 0.742 |
| PAL4Inpaint | 0.528 | 0.563 | 0.418 | 0.086 | 0.107 |
| PAL4VST | 0.602 | 0.608 | 0.791 | 0.006 | 0.001 |

HADM-L ranked local defects well but also returned at least one proposal on 12 of 15 negatives. Do not reject on any detection. The VST global ranking is based on five positives with almost no localization overlap. Prefer separate signals and manual review over averaging or automatic retries.

### Reproduce from a source checkout

```powershell
$models = "$env:LOCALAPPDATA\censor-studio\models\artifacts"
python -B scripts/eval_artifacts.py --device cuda --model-dir $models --out dev.json
python -B scripts/eval_artifacts.py --device cuda --model-dir $models --holdout --out holdout.json
python -B scripts/eval_had.py --model-dir $models --out had.json
cargo run --offline -p censor-core --example eval_blend -- original.png old_output.png mask.png
```

Paired fixtures require Pillow and bundled scikit-image data. `eval_had.py` explicitly fetches ranges of the public [HAD archive](https://github.com/wangkaihong/HADM#dataset-human-artifact-dataset-had) via curl, uses no local user images, and requires CUDA. All assessment tools are diagnostic only; no automatic regeneration or deletion.
