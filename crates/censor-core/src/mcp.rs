use anyhow::{Context as _, Result, anyhow, bail, ensure};
use axum::{
    Json, Router,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

use crate::{
    Engine, Region, region_edits,
    types::{AppConfig, RegionKind, now_secs},
};

mod batch;

const SERVER_NAME: &str = "censor-studio";
const SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");
const DEFAULT_PROTOCOL_VERSION: &str = "2025-03-26";

#[derive(Clone)]
struct HttpState {
    engine: Engine,
    token: Option<String>,
}

// ------------------------------------------------------------------ transport

/// Run in a dedicated server process. Native DLLs can print raw newlines to
/// stdout even with silent progress callbacks, breaking JSON-RPC framing.
/// Keep a private handle to the protocol pipe, and route the Windows CRT's
/// stdout to stderr before loading the first model. HTTP is unaffected.
pub async fn serve_stdio(engine: Engine) -> Result<()> {
    #[cfg(windows)]
    let mut stdout = {
        use std::os::windows::io::AsHandle;
        let pipe = std::io::stdout().as_handle().try_clone_to_owned()?;
        unsafe extern "C" {
            fn _dup2(src: i32, dst: i32) -> i32;
        }
        // SAFETY: 1 and 2 are the standard CRT descriptors. The cloned
        // handle above is independent of the descriptor replaced here.
        ensure!(unsafe { _dup2(2, 1) } == 0, "cannot isolate MCP stdout");
        tokio::fs::File::from_std(std::fs::File::from(pipe))
    };
    #[cfg(not(windows))]
    let mut stdout = tokio::io::stdout();
    let stdin = tokio::io::stdin();
    let mut lines = BufReader::new(stdin).lines();
    while let Some(line) = lines.next_line().await? {
        let line = line.trim().to_string();
        if line.is_empty() {
            continue;
        }
        let payload: Value = match serde_json::from_str(&line) {
            Ok(value) => value,
            Err(error) => {
                let response = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": {"code": -32700, "message": format!("parse error: {error}")},
                });
                write_line(&mut stdout, &response).await?;
                continue;
            }
        };
        let responses = handle_payload(&engine, payload).await;
        for response in responses {
            write_line(&mut stdout, &response).await?;
        }
    }
    Ok(())
}

async fn write_line(stdout: &mut (impl tokio::io::AsyncWrite + Unpin), value: &Value) -> Result<()> {
    let mut text = serde_json::to_string(value)?;
    text.push('\n');
    stdout.write_all(text.as_bytes()).await?;
    stdout.flush().await?;
    Ok(())
}

pub async fn serve_http(
    engine: Engine,
    host: &str,
    port: u16,
    token: Option<String>,
) -> Result<()> {
    let state = HttpState { engine, token };
    let app = Router::new()
        .route("/mcp", post(http_mcp).get(http_get))
        .route("/health", get(http_health))
        .with_state(state);
    let address = format!("{host}:{port}");
    let listener = tokio::net::TcpListener::bind(&address)
        .await
        .with_context(|| format!("failed to bind MCP HTTP server on {address}"))?;
    tracing::info!("MCP HTTP server listening on http://{address}/mcp");
    axum::serve(listener, app).await?;
    Ok(())
}

async fn http_health(State(state): State<HttpState>) -> Json<Value> {
    Json(json!({
        "ok": true,
        "name": SERVER_NAME,
        "version": SERVER_VERSION,
        "media": state.engine.media_count(),
    }))
}

async fn http_get(State(_state): State<HttpState>) -> Response {
    (
        StatusCode::METHOD_NOT_ALLOWED,
        Json(json!({"error": "use POST /mcp with JSON-RPC 2.0 messages"})),
    )
        .into_response()
}

async fn http_mcp(
    State(state): State<HttpState>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Response {
    if let Some(token) = &state.token {
        let expected = format!("Bearer {token}");
        let authorized = headers
            .get("authorization")
            .and_then(|value| value.to_str().ok())
            .map(|value| value == expected)
            .unwrap_or(false);
        if !authorized {
            return (
                StatusCode::UNAUTHORIZED,
                Json(json!({"error": "unauthorized"})),
            )
                .into_response();
        }
    }
    let was_batch = payload.is_array();
    let mut responses = handle_payload(&state.engine, payload).await;
    if responses.is_empty() {
        return StatusCode::ACCEPTED.into_response();
    }
    if was_batch {
        Json(Value::Array(responses)).into_response()
    } else {
        Json(responses.remove(0)).into_response()
    }
}

// ------------------------------------------------------------------ protocol

async fn handle_payload(engine: &Engine, payload: Value) -> Vec<Value> {
    match payload {
        Value::Array(items) => {
            let mut responses = Vec::new();
            for item in items {
                if let Some(response) = handle_request(engine, &item).await {
                    responses.push(response);
                }
            }
            responses
        }
        Value::Object(_) => handle_request(engine, &payload)
            .await
            .into_iter()
            .collect(),
        _ => vec![error_response(
            Value::Null,
            -32600,
            "invalid JSON-RPC request",
        )],
    }
}

fn ok_response(id: Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}

fn error_response(id: Value, code: i64, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
}

async fn handle_request(engine: &Engine, request: &Value) -> Option<Value> {
    let id = request.get("id").cloned();
    if id.is_none() {
        // Notification (e.g. notifications/initialized); no response.
        return None;
    }
    let id = id.unwrap_or(Value::Null);
    let method = request
        .get("method")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let params = request.get("params").cloned().unwrap_or(json!({}));
    let response = match method {
        "initialize" => {
            let requested = params
                .get("protocolVersion")
                .and_then(Value::as_str)
                .filter(|version| !version.is_empty())
                .unwrap_or(DEFAULT_PROTOCOL_VERSION);
            ok_response(
                id,
                json!({
                    "protocolVersion": requested,
                    "capabilities": {
                        "tools": {"listChanged": false},
                        "resources": {"listChanged": false, "subscribe": false},
                        "prompts": {"listChanged": false},
                        "logging": {}
                    },
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                    "instructions": "Detect censorship in manga/anime images and folders, inspect and edit per-region prompts/settings, preview inpainting windows, and run local inpainting. Use detect_and_inpaint for a scoped, resumable batch: explicit IDs, preserve prior detection and edits, skip existing outputs, no generation by default, no hooks or external backends. Generation requires a persisted mask from an earlier call and explicit matching preview approvals. Other tools retain their individual behavior and configured event hooks. Use audit_results with explicit IDs for QA; status reads the review ledger without running detectors. Never approve from scores alone."
                }),
            )
        }
        "ping" => ok_response(id, json!({})),
        "initialized" | "notifications/initialized" => ok_response(id, json!({})),
        "logging/setLevel" => ok_response(id, json!({})),
        "tools/list" => ok_response(id, json!({"tools": tool_definitions()})),
        "tools/call" => {
            let name = params
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            if name.is_empty() {
                error_response(id, -32602, "missing tool name")
            } else {
                let arguments = params.get("arguments").cloned().unwrap_or(json!({}));
                match call_tool(engine, &name, arguments).await {
                    Ok(value) => {
                        let text = serde_json::to_string_pretty(&value)
                            .unwrap_or_else(|_| value.to_string());
                        ok_response(
                            id,
                            json!({
                                "content": [{"type": "text", "text": text}],
                                "structuredContent": value,
                                "isError": false,
                            }),
                        )
                    }
                    Err(error) => ok_response(
                        id,
                        json!({
                            "content": [{"type": "text", "text": format!("{error:#}")}],
                            "isError": true,
                        }),
                    ),
                }
            }
        }
        "resources/list" => ok_response(id, json!({"resources": resource_definitions()})),
        "resources/templates/list" => ok_response(id, json!({"resourceTemplates": []})),
        "resources/read" => {
            let uri = params
                .get("uri")
                .and_then(Value::as_str)
                .unwrap_or_default();
            match read_resource(engine, uri) {
                Ok(text) => ok_response(
                    id,
                    json!({
                        "contents": [{"uri": uri, "mimeType": "application/json", "text": text}]
                    }),
                ),
                Err(error) => error_response(id, -32602, &format!("{error:#}")),
            }
        }
        "prompts/list" => ok_response(id, json!({"prompts": []})),
        _ => error_response(id, -32601, &format!("unknown method {method:?}")),
    };
    Some(response)
}

fn resource_definitions() -> Value {
    json!([
        {"uri": "censor://config", "name": "config", "description": "Current application config (get_config)", "mimeType": "application/json"},
        {"uri": "censor://status", "name": "status", "description": "Engine status, model/runtime resolution, media counts", "mimeType": "application/json"},
        {"uri": "censor://media", "name": "media", "description": "Loaded media summaries", "mimeType": "application/json"},
        {"uri": "censor://jobs", "name": "jobs", "description": "Recent jobs", "mimeType": "application/json"},
        {"uri": "censor://events", "name": "events", "description": "Recent events (last 100)", "mimeType": "application/json"},
        {"uri": "censor://hooks", "name": "hooks", "description": "Hook definitions and recent hook results", "mimeType": "application/json"},
        {"uri": "censor://regions/{media_id}", "name": "regions", "description": "Regions for a media id", "mimeType": "application/json"},
    ])
}

fn read_resource(engine: &Engine, uri: &str) -> Result<String> {
    let value = match uri {
        "censor://config" => serde_json::to_value(engine.config())?,
        "censor://status" => engine.status(),
        "censor://media" => json!({"media": engine.list_media()}),
        "censor://jobs" => json!({"jobs": engine.list_jobs()}),
        "censor://events" => json!({"events": engine.list_events(None, Some(100))}),
        "censor://hooks" => json!({
            "hooks": engine.config().hooks,
            "results": engine.list_hook_results(Some(50)),
        }),
        other if other.starts_with("censor://regions/") => {
            let media_id = other.trim_start_matches("censor://regions/");
            json!({"media_id": media_id, "regions": region_list(engine, media_id, &engine.get_regions(media_id)?)})
        }
        other => bail!("unknown resource URI {other:?}"),
    };
    Ok(serde_json::to_string_pretty(&value)?)
}

// --------------------------------------------------------------- tool schemas

fn schema(properties: Value, required: &[&str]) -> Value {
    json!({
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": true,
    })
}

fn tool(name: &str, description: &str, input_schema: Value) -> Value {
    json!({"name": name, "description": description, "inputSchema": input_schema})
}

fn polygon_schema() -> Value {
    json!({"type":"array","description":"Absolute [x,y] pixel vertices, at least three. Omit bbox to derive it automatically. [] clears the override.",
        "items":{"type":"array","minItems":2,"maxItems":2,"items":{"type":"integer","minimum":0}}})
}

fn inspection_schema() -> Value {
    schema(json!({"media_id":{"type":"string"}, "version_id":{"type":"string"},
        "detectors":{"type":"array","oneOf":[{"const":["auto"]},
          {"items":{"type":"string","enum":["pal","vst","hadm-l","hadm-g"]}}],
          "description":"Omit or use [\"auto\"] for installed HADM on nonempty masks; [] for math only. Explicit list overrides auto. Math always runs."}}), &["media_id"])
}

fn bbox_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "x": {"type": "integer", "minimum": 0},
            "y": {"type": "integer", "minimum": 0},
            "width": {"type": "integer", "minimum": 1},
            "height": {"type": "integer", "minimum": 1}
        },
        "required": ["x", "y", "width", "height"]
    })
}

fn settings_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "negative_prompt": {"type": "string"},
            "clear_negative_prompt": {"type": "boolean"},
            "steps": {"type": "integer", "minimum": 1, "maximum": 200},
            "true_cfg_scale": {"type": "number", "minimum": 0},
            "denoise": {"type": "number", "minimum": 0, "maximum": 1},
            "seed": {"type": "integer"},
            "output_resolution": {"type": "integer", "minimum": 64, "maximum": 4096},
            "window_context": {"type": "integer", "minimum": 0, "maximum": 4096},
            "merge_windows": {"type": "boolean"},
            "model": {"type": "string"},
            "clear_model": {"type": "boolean"},
            "extra": {"type": "object", "description": "Extra template variables; null removes a key"}
        }
    })
}

fn tool_definitions() -> Vec<Value> {
    let mut add = schema(json!({
        "kind": {"type":"string","enum":["mosaic","black_bar","white_bar","manual"]},
        "bbox":bbox_schema(), "polygon":polygon_schema(), "label":{"type":"string"}, "enabled":{"type":"boolean"},
        "prompt":{"type":"string"}, "confidence":{"type":"number"}, "settings": settings_schema()
    }), &[]);
    add["anyOf"] = json!([{"required":["bbox"]},{"required":["polygon"]}]);
    let mut patch = schema(add["properties"].clone(), &[]);
    for key in ["clear_prompt", "clear_label"] {
        patch["properties"][key] = json!({"type":"boolean"});
    }
    let mut single = add.clone();
    single["properties"]["media_id"] = json!({"type":"string"});
    single["required"] = json!(["media_id"]);
    let detectors = inspection_schema()["properties"]["detectors"].clone();
    let scoped_ids = |max: usize| json!({"type":"array","minItems":1,"maxItems":max,"uniqueItems":true,"items":{"type":"string"}});
    let mut comparison = inspection_schema();
    comparison["properties"]["bbox"] = bbox_schema();
    vec![
        tool(
            "status",
            "Report engine status: media counts, resolved eromanga-seg model path, torch runtime directory, resolved native Qwen assets/diffusion DLL, active inpainting backend, jobs/events counts.",
            schema(json!({}), &[]),
        ),
        tool(
            "get_config",
            "Return the current AppConfig JSON (detection, qwen, output, hooks, server).",
            schema(json!({}), &[]),
        ),
        tool(
            "set_config",
            "Update config. Pass `patch` for a deep partial merge (e.g. {\"detection\":{\"threshold\":0.4}}), or `config` to replace the whole config, or `reset`: true. Config is validated and saved to disk.",
            schema(
                json!({
                    "patch": {"type": "object"},
                    "config": {"type": "object", "description": "Full AppConfig object"},
                    "reset": {"type": "boolean"}
                }),
                &[],
            ),
        ),
        tool("reset_config", "Reset config to defaults and save it.", schema(json!({}), &[])),
        tool(
            "add_media",
            "Add one or more image files and/or folders (recursive). Supports every image format bundled with the `image` crate: png, jpg/jpeg/jfif, webp, gif, bmp, tiff, tga, ico, pnm/pbm/pgm/ppm/pam, qoi, avif, hdr, exr, farbfeld. Sidecar regions are loaded automatically.",
            schema(
                json!({
                    "paths": {"type": "array", "minItems": 1, "items": {"type": "string"}, "description": "Files or folders to scan; directory scans exclude generated layers and results"},
                    "offset": {"type": "integer", "minimum": 0, "description": "Start of the response page (all inputs are imported)"},
                    "limit": {"type": "integer", "minimum": 1, "description": "Maximum imported records shown, e.g. 20. Repeat with next_offset until null."}
                }),
                &["paths"],
            ),
        ),
        tool(
            "list_media",
            "List loaded media summaries (id, path, dimensions, region counts, output path, warnings).",
            schema(json!({}), &[]),
        ),
        tool(
            "get_media",
            "Return one media entry including its regions, sidecar paths, warnings and output path.",
            schema(json!({"media_id": {"type": "string"}}), &["media_id"]),
        ),
        tool(
            "remove_media",
            "Remove a media entry from the in-memory library (does not delete files).",
            schema(json!({"media_id": {"type": "string"}}), &["media_id"]),
        ),
        tool(
            "clear_media",
            "Clear all loaded media from the in-memory library (does not delete files).",
            schema(json!({}), &[]),
        ),
        tool(
            "detect_media",
            "Detect bars and mosaic with built-in rules and optional Er0mangaSeg (ONNX or TorchScript). Save mask/overlay/sidecar. A failed model reports a warning and leaves built-in detection active.",
            schema(json!({"media_id": {"type": "string"}}), &["media_id"]),
        ),
        tool(
            "detect_all",
            "Run detection on the given media ids or every loaded media item as a tracked job. Returns the finished job.",
            schema(
                json!({"media_ids": {"type": "array", "items": {"type": "string"}}}),
                &[],
            ),
        ),
        tool(
            "get_regions",
            "Get full id and session-only short_id for each region. Never infer R numbers from sidecars or order. Refresh after reimport. compact:true omits prompts, settings and vertices. confidence is mask support, not a probability.",
            schema(json!({"media_id":{"type":"string"},"compact":{"type":"boolean"}}), &["media_id"]),
        ),
        tool("refine_region", "Preview isolated dark/white strips inside a bbox with margin. No edits. Empty suggestions include reason; review the crop, never fill the loose box.",
            schema(json!({"media_id":{"type":"string"},"bbox":bbox_schema()}), &["media_id","bbox"])),
        tool("add_region", "Add one tight shape per strip, never the surrounding object. Manual fills EVERY pixel inside the polygon or bbox. Omit bbox with polygon. enabled defaults to true; set false for drafts.", single),
        tool("update_region", "Patch a region by id or short_id. Providing a polygon without bbox recomputes its bounds.",
            schema(json!({"media_id":{"type":"string"},"region_id":{"type":"string"},"patch":patch}), &["media_id","region_id","patch"])),
        tool("update_regions_batch", "Validate all edits on one page before saving once. Use {region_id,patch} or {add:{polygon:...}}. regions and count cover changed rows only; total_count and enabled_count cover the page. Use compact:true for large batches.",
            schema(json!({"media_id":{"type":"string"}, "compact":{"type":"boolean"}, "edits":{"type":"array","minItems":1,"maxItems":128,"items":{"oneOf":[
                schema(json!({"region_id":{"type":"string"},"patch":patch}), &["region_id","patch"]),
                schema(json!({"add":add}), &["add"])
            ]}}}), &["media_id","edits"])),
        tool("audit_results", "Returns rows[] keyed by media_id, counts and total. Explicit IDs only. run: inspect verified live results once and persist QA locally. status: read only; report: compact read-only evidence; refresh: recheck and clear prior verdict. details:true returns cached findings in run/status/refresh. ready_to_report is NOT all_passed. No generation.",
            schema(json!({"media_ids":scoped_ids(64),"mode":{"type":"string","enum":["run","status","refresh","report"]},"details":{"type":"boolean"},"detectors":detectors}), &["media_ids"])),
        tool("record_review", "Persist a visual decision for one unchanged live result. Copy audit_results rows[].record_args, add verdict, visual_checked and note. Never pass on scores alone. Include concrete evidence in note.",
            schema(json!({"media_id":{"type":"string"},"review_id":{"type":"string"},"detectors":detectors,"verdict":{"type":"string","enum":["passed","defective","unverified"]},"visual_checked":{"type":"boolean"},"note":{"type":"string","minLength":1,"maxLength":1000}}),
                &["media_id","review_id","verdict","visual_checked","note"])),
        tool("rank_results", "Advisory order of 2-8 generated or derived versions for one image; excludes incomplete checks. Different masks may not be comparable. Never restores or approves.",
            schema(json!({"media_id":{"type":"string"},"version_ids":{"type":"array","minItems":2,"maxItems":8,"uniqueItems":true,"items":{"type":"string"}},"detectors":detectors}), &["media_id","version_ids"])),
        tool("render_review_sheet", "Create temporary PNGs for 1-16 verified live results. Rows show only mask tiles with margin at native 1:1: source on the left, saved result on the right. Review every sheet. No model calls.",
            schema(json!({"media_ids":scoped_ids(16)}), &["media_ids"])),
        tool("render_comparison", "Inspect and write a new temporary 2x2 PNG: source, effective mask / result, findings. Optional bbox for 1:1 crop. See comparison.output.", comparison),
        tool(
            "remove_region",
            "Remove a region from a media item.",
            schema(
                json!({"media_id": {"type": "string"}, "region_id": {"type": "string"}}),
                &["media_id", "region_id"],
            ),
        ),
        tool("inspect_artifacts", "Review saved result with its verified snapshot mask if matched, otherwise current annotations. Optional explicit version_id. Scores are not probabilities. Check complete and errors.", inspection_schema()),
        tool("render_artifact_overlay", "Inspect and write a separate new diagnostic PNG. Red: math, blue: PAL, orange: HADM.", inspection_schema()),
        tool("list_results", "List local result versions for this source and output location, newest first.",
            schema(json!({"media_id":{"type":"string"}}), &["media_id"])),
        tool("snapshot_result", "Back up an existing output with CURRENT annotations, e.g. before editing a legacy result. Does not verify alignment.",
            schema(json!({"media_id":{"type":"string"}}), &["media_id"])),
        tool("import_result_candidate", "Use only for authorized repairs. Archive a static PNG/WebP edit against a verified base version, rejecting ANY change outside its mask. Does not replace the live output, mask or annotations.",
            schema(json!({"media_id":{"type":"string"},"base_version_id":{"type":"string"},"candidate_path":{"type":"string","description":"Absolute path to the edited image"}}), &["media_id","base_version_id","candidate_path"])),
        tool("sharpen_result", "Use only for authorized repairs. Create an inactive, locally sharpened version inside bbox AND verified mask. Radius = Gaussian sigma. PNG or WebP output. No generation, no automatic approval or restore.",
            schema(json!({"media_id":{"type":"string"},"base_version_id":{"type":"string"},"bbox":bbox_schema(),"radius":{"type":"number","minimum":0.5,"maximum":3.0},"amount":{"type":"number","exclusiveMinimum":0,"maximum":1.5}}), &["media_id","base_version_id","bbox","radius","amount"])),
        tool("compare_results", "Compare two saved versions with their respective masks. Omit right_id for the current result. Lower risk is advisory, never an automatic winner.",
            schema(json!({"media_id":{"type":"string"},"left_id":{"type":"string"},"right_id":{"type":"string"},
                "detectors":inspection_schema()["properties"]["detectors"]}), &["media_id","left_id"])),
        tool("restore_result", "Replace live output and annotations with a verified local version. Backs up prior state. Only on explicit request.",
            schema(json!({"media_id":{"type":"string"},"version_id":{"type":"string"}}), &["media_id","version_id"])),
        tool(
            "preview_plan",
            "Compute inpainting windows without running a backend: bboxes, merged region ids, final prompt, negative prompt and effective per-region settings. Check mask_check.blocked_at (null required), prompt overrides and window merging. Windows are not masks.",
            schema(json!({"media_id": {"type": "string"}}), &["media_id"]),
        ),
        tool(
            "inpaint_media",
            "Inpaint enabled regions with local LaMa Manga (auto acceleration, no prompts), native Qwen, fill preview, ComfyUI or command. Save the masked result and return the report.",
            schema(json!({"media_id": {"type": "string"}}), &["media_id"]),
        ),
        tool(
            "inpaint_all",
            "Run inpainting on the given media ids or all loaded media items as a tracked job. Returns the finished job.",
            schema(
                json!({"media_ids": {"type": "array", "items": {"type": "string"}}}),
                &[],
            ),
        ),
        tool(
            "detect_and_inpaint",
            "Scoped resumable batch, explicit IDs only. Skip existing outputs; preserve detection and edits; detect fresh pages only. Default previews without generation. To generate, review the persisted mask/windows from a PREVIOUS call, then pass generate:true and approvals:[{media_id,preview_id}]. Changed inputs invalidate approval; freshly detected pages cannot generate in the same call. Local backends only, no hooks. Math-only audit uses the existing ledger, never automatic approval. Reimport sources and repeat after restart. Returns compact rows, counts and exceptions.",
            batch::schema(),
        ),
        tool("list_jobs", "List jobs (detect/inpaint) with status, progress, outputs and logs.", schema(json!({}), &[])),
        tool(
            "get_job",
            "Get one job by id.",
            schema(json!({"job_id": {"type": "string"}}), &["job_id"]),
        ),
        tool(
            "cancel_job",
            "Request cancellation of a job (takes effect between media items).",
            schema(json!({"job_id": {"type": "string"}}), &["job_id"]),
        ),
        tool(
            "list_events",
            "List recent engine events (media.scanned, detection.*, regions.updated, inpaint.*, outputs.exported, job.*, config.updated) that hooks listen to.",
            schema(
                json!({"since_ts": {"type": "integer"}, "limit": {"type": "integer"}}),
                &[],
            ),
        ),
        tool(
            "list_hooks",
            "Return hook configuration: enabled flag and hook definitions (event pattern, command, args, enabled, timeout_secs). Hooks run on matching events with CENSOR_EVENT/CENSOR_EVENT_JSON env and template placeholders.",
            schema(json!({}), &[]),
        ),
        tool(
            "list_hook_results",
            "Return recent hook execution results (command, success, exit code, stdout/stderr, duration).",
            schema(json!({"limit": {"type": "integer"}}), &[]),
        ),
        tool(
            "render_overlay",
            "Regenerate the red mask overlay PNG for a media item. Pass region_id to also highlight that region (amber when enabled, steel blue when disabled) and outline its bbox; the highlighted preview is written to a temporary PNG.",
            schema(
                json!({
                    "media_id": {"type": "string"},
                    "region_id": {"type": "string"}
                }),
                &["media_id"],
            ),
        ),
        tool(
            "set_export_dir",
            "Set the export folder for inpaint outputs and persist it in config (empty dir clears it). With export_existing (default true) all already-finished outputs are copied there immediately. Returns the config and export report.",
            schema(
                json!({
                    "dir": {"type": "string"},
                    "export_existing": {"type": "boolean"}
                }),
                &["dir"],
            ),
        ),
        tool(
            "export_outputs",
            "Copy every finished inpaint output into dir (defaults to config.output.dir), creating the folder if needed. Returns counts and per-media paths. Does not change config; use set_export_dir to change the configured folder.",
            schema(json!({"dir": {"type": "string"}}), &[]),
        ),
    ]
}

// ---------------------------------------------------------------- tool calls

fn required_str(args: &Value, key: &str) -> Result<String> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| anyhow!("missing required string argument {key:?}"))
}

fn optional_strings(args: &Value, key: &str) -> Result<Option<Vec<String>>> {
    // Only omission means “all”. A malformed or empty selection from an
    // agent must never expand to unrelated images already in the library.
    let Some(value) = args.get(key) else { return Ok(None) };
    let items: Vec<String> = serde_json::from_value(value.clone())
        .with_context(|| format!("{key} must be an array of strings"))?;
    ensure!(!items.is_empty() && items.iter().all(|v| !v.trim().is_empty()),
        "{key} must contain at least one entry and no blank strings");
    Ok(Some(items))
}

fn region_value(engine: &Engine, media_id: &str, region: &Region) -> Value {
    let mut value = json!(region);
    value["short_id"] = json!(engine.region_alias(media_id, &region.id));
    value
}

fn region_list(engine:&Engine, media_id:&str, regions:&[Region]) -> Vec<Value> {
    regions.iter().map(|r|region_value(engine,media_id,r)).collect()
}

fn region_rows(engine: &Engine, id: &str, regions: &[Region], compact: bool) -> Vec<Value> {
    if !compact {
        return region_list(engine, id, regions);
    }
    regions.iter().map(|r| json!({
        "id": r.id, "short_id": engine.region_alias(id, &r.id), "kind": r.kind,
        "bbox": r.bbox, "enabled": r.enabled, "has_polygon": r.polygon.is_some(),
    })).collect()
}

async fn call_tool(engine: &Engine, name: &str, args: Value) -> Result<Value> {
    match name {
        "status" => {
            let mut status = engine.status();
            status["server_version"] = json!(SERVER_VERSION);
            status["capabilities"] = json!({"review_report":true,"verified_candidates":true,
                "native_review_tiles":true,"mask_guard":true,"lossless_auto":true,"record_args":true,
                "compact_regions":true,"refine_reason":true,"scoped_batch":true});
            Ok(status)
        }
        "get_config" => Ok(serde_json::to_value(engine.config())?),
        "set_config" => {
            let reset = args.get("reset").and_then(Value::as_bool).unwrap_or(false);
            let config = if let Some(config) = args.get("config") {
                let parsed: AppConfig =
                    serde_json::from_value(config.clone()).context("invalid config object")?;
                engine.set_config(parsed)?
            } else if let Some(patch) = args.get("patch") {
                engine.patch_config(patch.clone())?
            } else if reset {
                engine.reset_config()?
            } else {
                bail!("pass `patch`, `config` or `reset: true`")
            };
            Ok(json!({"saved": true, "config": config, "path": engine.config_path()}))
        }
        "reset_config" => {
            let config = engine.reset_config()?;
            Ok(json!({"saved": true, "config": config, "path": engine.config_path()}))
        }
        "add_media" => {
            let offset = args.get("offset").cloned().map(serde_json::from_value::<usize>).transpose()?.unwrap_or(0);
            let limit = args.get("limit").cloned().map(serde_json::from_value::<usize>).transpose()?.unwrap_or(usize::MAX);
            ensure!(limit > 0, "limit must be positive");
            let paths: Vec<std::path::PathBuf> = optional_strings(&args, "paths")?
                .ok_or_else(|| anyhow!("missing required array argument \"paths\""))?
                .into_iter()
                .map(Into::into)
                .collect();
            let end = offset.saturating_add(limit);
            let scanner = engine.clone();
            let scan = tokio::task::spawn_blocking(move || scanner.add_paths(&paths))
                .await
                .map_err(|error| anyhow!("scan task failed: {error}"))??;
            let added: Vec<Value> = scan
                .media
                .iter()
                .skip(offset)
                .take(limit)
                .map(|media| {
                    json!({
                        "id": media.id,
                        "path": media.path,
                        "relative": media.relative,
                        "name": media.name,
                        "folder": media.folder,
                        "width": media.width,
                        "height": media.height,
                        "format": media.format,
                        "bytes": media.bytes,
                        "detected": media.detected,
                        "regions": media.regions.len(),
                        "enabled_regions": media.regions.iter().filter(|r| r.enabled).count(),
                        "output_path": media.output_path,
                        "warnings": media.warnings,
                    })
                })
                .collect();
            Ok(json!({
                "added_count": scan.media.len(),
                "next_offset": (end < scan.media.len()).then_some(end),
                "added": added,
                "skipped": scan.skipped,
                "total_media": engine.media_count(),
            }))
        }
        "list_media" => {
            let media = engine.list_media();
            Ok(json!({"count": media.len(), "media": media}))
        }
        "get_media" => {
            let media_id = required_str(&args, "media_id")?;
            let media = engine.get_media(&media_id)?;
            let mut value = serde_json::to_value(&media)?;
            value["regions"] = json!(region_list(engine,&media_id,&media.regions));
            Ok(value)
        }
        "remove_media" => {
            let media_id = required_str(&args, "media_id")?;
            engine.remove_media(&media_id)?;
            Ok(json!({"removed": media_id}))
        }
        "clear_media" => {
            engine.clear_media();
            Ok(json!({"cleared": true}))
        }
        "detect_media" => {
            let media_id = required_str(&args, "media_id")?;
            let media = engine.detect_media(&media_id).await?;
            Ok(json!({
                "media_id": media.id,
                "detected": media.detected,
                "regions": region_list(engine,&media_id,&media.regions),
                "warnings": media.warnings,
                "mask_path": media.mask_path,
                "overlay_path": media.overlay_path,
                "region_count": media.regions.len(),
            }))
        }
        "detect_all" => {
            let ids = optional_strings(&args, "media_ids")?;
            let job = engine.detect_many(ids).await?;
            Ok(serde_json::to_value(job)?)
        }
        "get_regions" => {
            let media_id = required_str(&args, "media_id")?;
            let regions = engine.get_regions(&media_id)?;
            let compact = args.get("compact").and_then(Value::as_bool).unwrap_or(false);
            Ok(json!({"media_id": media_id, "count": regions.len(),
                "enabled_count":regions.iter().filter(|r|r.enabled).count(),
                "regions":region_rows(engine,&media_id,&regions,compact)}))
        }
        "refine_region" => {
            let id = required_str(&args, "media_id")?;
            let bbox = serde_json::from_value(args["bbox"].clone()).context("expected bbox")?;
            let media = engine.get_media(&id)?;
            let image = crate::media::decode_image(&media.path)?.into_rgb8();
            let preview = crate::refine::preview(&image, bbox)?;
            Ok(json!({"media_id":id,"suggestions":preview.suggestions,"reason":preview.reason,"applied":false}))
        }
        "update_regions_batch" => {
            let id = required_str(&args, "media_id")?;
            let edits = region_edits::batch(&args["edits"])?;
            let regions = engine.edit_regions(&id, edits)?;
            let compact = args.get("compact").and_then(Value::as_bool).unwrap_or(false);
            let (total, enabled) = engine.region_counts(&id)?;
            Ok(json!({"media_id":id, "count":regions.len(), "total_count":total,"enabled_count":enabled,
                "regions":region_rows(engine,&id,&regions,compact)}))
        }
        "add_region" => {
            let media_id = required_str(&args, "media_id")?;
            let mut request = args;
            request.as_object_mut().unwrap().remove("media_id");
            let region = engine.add_region(&media_id, region_edits::addition(request)?)?;
            Ok(json!({"media_id": media_id, "region": region_value(engine,&media_id,&region)}))
        }
        "update_region" => {
            let media_id = required_str(&args, "media_id")?;
            let region_id = required_str(&args, "region_id")?;
            let patch_value = if let Some(patch) = args.get("patch") {
                patch.clone()
            } else {
                let mut rest = args.as_object().cloned().unwrap_or_default();
                rest.remove("media_id");
                rest.remove("region_id");
                Value::Object(rest)
            };
            let region = engine.update_region(&media_id, &region_id, region_edits::patch(patch_value)?)?;
            Ok(json!({"media_id": media_id, "region": region_value(engine,&media_id,&region)}))
        }
        "remove_region" => {
            let media_id = required_str(&args, "media_id")?;
            let region_id = required_str(&args, "region_id")?;
            let region_id = engine.resolve_region(&media_id,&region_id)?;
            engine.remove_region(&media_id, &region_id)?;
            Ok(json!({"media_id": media_id, "removed": region_id}))
        }
        "render_review_sheet" => {
            let ids = optional_strings(&args,"media_ids")?.context("missing media_ids")?;
            let engine = engine.clone();
            tokio::task::spawn_blocking(move || crate::sheets::render(&engine, &ids)).await?
        }
        "audit_results" | "record_review" | "rank_results" => {
            let detectors = serde_json::from_value(args.get("detectors").cloned().unwrap_or(json!(["auto"])))?;
            let ledger = tokio::task::spawn_blocking(move || crate::audit::Ledger::open(detectors)).await??;
            if name == "audit_results" {
                let ids = optional_strings(&args,"media_ids")?.context("missing media_ids")?;
                let mode = args.get("mode").map(|v|v.as_str().context("invalid mode")).transpose()?.unwrap_or("run");
                let details = args.get("details").map(|v|v.as_bool().context("invalid details")).transpose()?.unwrap_or(false);
                ledger.audit(engine, &ids, mode, details).await
            } else {
                let id = required_str(&args,"media_id")?;
                if name == "record_review" {
                    ledger.record(engine,&id,&required_str(&args,"review_id")?,&args)
                } else {
                    let ids = optional_strings(&args,"version_ids")?.context("missing version_ids")?;
                    ledger.rank(engine,&id,&ids).await
                }
            }
        }
        "import_result_candidate" | "sharpen_result" => {
            let id = required_str(&args, "media_id")?;
            let base = required_str(&args, "base_version_id")?;
            let edit = if name == "import_result_candidate" {
                crate::versions::Edit::Import(required_str(&args, "candidate_path")?.into())
            } else {
                let amount: f32 = serde_json::from_value(args["amount"].clone())?;
                ensure!(amount > 0.0, "expected positive amount");
                crate::versions::Edit::Sharpen {
                    bbox: serde_json::from_value(args["bbox"].clone())?,
                    radius: serde_json::from_value(args["radius"].clone())?,
                    amount,
                }
            };
            let engine = engine.clone();
            tokio::task::spawn_blocking(move || engine.derive_result(&id, &base, edit)).await?
        }
        "list_results" => engine.list_results(&required_str(&args, "media_id")?),
        "snapshot_result" => Ok(json!({"version_id":engine.snapshot_result(&required_str(&args, "media_id")?)?})),
        "restore_result" => engine.restore_result(&required_str(&args, "media_id")?, &required_str(&args, "version_id")?),
        "inspect_artifacts" | "render_comparison" | "render_artifact_overlay" | "compare_results" => {
            let id = required_str(&args, "media_id")?;
            let detectors: Vec<String> = serde_json::from_value(args.get("detectors").cloned().unwrap_or(json!(["auto"])))?;
            let optional_id = |key| args.get(key).map(|_| required_str(&args, key)).transpose();
            if name == "compare_results" {
                let left_id = required_str(&args, "left_id")?;
                let right_id = optional_id("right_id")?;
                let left = engine.inspect_result(&id, Some(&left_id), &detectors, false).await?;
                let right = engine.inspect_result(&id, right_id.as_deref(), &detectors, false).await?;
                Ok(json!({"left": left, "right":right, "math_delta_right_minus_left":
                    right["math"]["score"].as_f64().unwrap() - left["math"]["score"].as_f64().unwrap()}))
            } else if name == "render_comparison" {
                let bbox = args.get("bbox").cloned().map(serde_json::from_value).transpose()?;
                let dest = std::env::temp_dir().join(format!("qa-{}.censor-overlay.png",uuid::Uuid::new_v4()));
                engine.inspect_view(&id, optional_id("version_id")?.as_deref(), &detectors, false, Some((&dest,bbox))).await
            } else {
                engine.inspect_result(&id, optional_id("version_id")?.as_deref(), &detectors, name == "render_artifact_overlay").await
            }
        }
        "preview_plan" => {
            let media_id = required_str(&args, "media_id")?;
            let windows = engine.preview_plan(&media_id)?;
            let check = engine.mask_check(&media_id)?;
            Ok(json!({"media_id": media_id, "window_count": windows.len(), "windows": windows, "mask_check": check}))
        }
        "inpaint_media" => {
            let media_id = required_str(&args, "media_id")?;
            let report = engine.inpaint_media(&media_id).await?;
            Ok(serde_json::to_value(report)?)
        }
        "inpaint_all" => {
            let ids = optional_strings(&args, "media_ids")?;
            let job = engine.inpaint_many(ids).await?;
            Ok(serde_json::to_value(job)?)
        }
        "detect_and_inpaint" => batch::run(engine, args).await,
        "list_jobs" => {
            let jobs = engine.list_jobs();
            Ok(json!({"count": jobs.len(), "jobs": jobs}))
        }
        "get_job" => {
            let job_id = required_str(&args, "job_id")?;
            Ok(serde_json::to_value(engine.get_job(&job_id)?)?)
        }
        "cancel_job" => {
            let job_id = required_str(&args, "job_id")?;
            let job = engine.cancel_job(&job_id)?;
            Ok(serde_json::to_value(job)?)
        }
        "list_events" => {
            let since_ts = args.get("since_ts").and_then(Value::as_u64);
            let limit = args
                .get("limit")
                .and_then(Value::as_u64)
                .map(|value| value as usize);
            let events = engine.list_events(since_ts, limit);
            Ok(json!({"now": now_secs(), "count": events.len(), "events": events}))
        }
        "list_hooks" => {
            let config = engine.config();
            Ok(json!({
                "enabled": config.hooks.enabled,
                "hooks": config.hooks.hooks,
                "results": engine.list_hook_results(Some(20)),
                "event_names": [
                    "media.scanned", "media.removed", "media.cleared",
                    "config.updated",
                    "detection.started", "detection.finished", "detection.failed",
                    "regions.updated",
                    "inpaint.before", "inpaint.finished", "inpaint.failed",
                    "outputs.exported",
                    "job.started", "job.finished"
                ]
            }))
        }
        "list_hook_results" => {
            let limit = args
                .get("limit")
                .and_then(Value::as_u64)
                .map(|value| value as usize);
            Ok(json!({"results": engine.list_hook_results(limit)}))
        }
        "render_overlay" => {
            let media_id = required_str(&args, "media_id")?;
            let region_id = args
                .get("region_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_string);
            if let Some(region_id) = &region_id {
                let region_id = engine.resolve_region(&media_id,region_id)?;
                let image = engine.render_overlay_image(&media_id, Some(&region_id))?;
                let dir = std::env::temp_dir().join("censor-studio-overlays");
                std::fs::create_dir_all(&dir)?;
                let safe_media: String = media_id
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                    .collect();
                let safe_region: String = region_id
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                    .collect();
                let path = dir.join(format!("{safe_media}-{safe_region}.png"));
                image.save_with_format(&path, image::ImageFormat::Png)?;
                Ok(json!({
                    "media_id": media_id,
                    "region_id": region_id,
                    "overlay_path": path,
                    "highlighted": true,
                }))
            } else {
                let path = engine.render_overlay(&media_id)?;
                Ok(json!({"media_id": media_id, "overlay_path": path, "highlighted": false}))
            }
        }
        "set_export_dir" => {
            let dir = args
                .get("dir")
                .and_then(Value::as_str)
                .map(str::trim)
                .ok_or_else(|| anyhow!("missing required string argument \"dir\""))?;
            let export_existing = args
                .get("export_existing")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let path = if dir.is_empty() {
                None
            } else {
                Some(std::path::PathBuf::from(dir))
            };
            engine.set_export_dir(path, export_existing)
        }
        "export_outputs" => {
            let dir = args
                .get("dir")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(std::path::Path::new);
            engine.export_outputs(dir)
        }
        other => bail!("unknown tool {other:?}"),
    }
}

// Keep `RegionKind` imported for schema consistency in future tools.
#[allow(dead_code)]
fn _region_kind_values() -> Vec<&'static str> {
    [
        RegionKind::Mosaic,
        RegionKind::BlackBar,
        RegionKind::WhiteBar,
        RegionKind::Manual,
    ]
    .iter()
    .map(RegionKind::as_str)
    .collect()
}


#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn scoped_calls_do_not_fall_back_to_the_entire_library() {
        let engine = Engine::with_config(AppConfig::default());
        for name in ["detect_all", "inpaint_all", "detect_and_inpaint"] {
            for ids in [json!([]), json!(null), json!("oops"), json!([42]), json!([""])] {
                assert!(call_tool(&engine, name, json!({"media_ids": ids})).await.is_err());
            }
        }
        assert!(engine.list_jobs().is_empty());
    }

    #[tokio::test]
    async fn paged_import_reports_existing_results_without_reimporting_them() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let engine = Engine::with_config(AppConfig::default());
        for name in ["a.png", "b.png", "a_decensored.png"] {
            image::GrayImage::new(8, 8).save(dir.path().join(name))?;
        }
        let mut args = json!({"paths": [dir.path()], "limit": 1});
        let first = call_tool(&engine, "add_media", args.clone()).await?;
        assert_eq!(first["added_count"], 2);
        assert_eq!(first["added"][0]["output_path"], json!(dir.path().join("a_decensored.png")));
        assert_eq!(first["next_offset"], 1);
        args["offset"] = first["next_offset"].clone();
        let second = call_tool(&engine, "add_media", args).await?;
        assert_eq!(second["added"][0]["name"], "b.png");
        assert!(second["added"][0]["output_path"].is_null());
        assert!(second["next_offset"].is_null());
        assert_eq!(engine.media_count(), 2);
        Ok(())
    }

    #[tokio::test]
    async fn paged_import_skips_bad_annotations_and_preserves_saved_edits() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let engine = Engine::with_config(AppConfig::default());
        let source = dir.path().join("a.png");
        let bad = dir.path().join("b.png");
        for name in ["a.png", "b.png", "c.png"] {
            image::GrayImage::new(16, 16).save(dir.path().join(name))?;
        }
        let first = call_tool(&engine, "add_media", json!({"paths":[source]})).await?;
        let id = first["added"][0]["id"].clone();
        call_tool(&engine, "add_region", json!({
            "media_id":id, "bbox":{"x":2,"y":2,"width":3,"height":3},
            "enabled":false, "prompt":"saved edit"
        })).await?;
        let sidecar = crate::media::sidecar_path(&source);
        let saved = std::fs::read(&sidecar)?;
        std::fs::write(crate::media::sidecar_path(&bad), b"invalid")?;
        let mut args = json!({"paths":[dir.path()],"limit":1});
        let first = call_tool(&engine, "add_media", args.clone()).await?;
        assert_eq!(first["added_count"], 2);
        assert_eq!(first["added"][0]["id"], id);
        assert_eq!(first["next_offset"], 1);
        assert_eq!(first["skipped"][0]["path"], json!(bad));
        assert!(first["skipped"][0]["error"].as_str().unwrap().contains("invalid sidecar"));
        args["offset"] = first["next_offset"].clone();
        let second = call_tool(&engine, "add_media", args).await?;
        assert_eq!(second["added"][0]["name"], "c.png");
        assert!(second["next_offset"].is_null());
        assert_eq!(engine.media_count(), 2);
        let regions = call_tool(&engine, "get_regions", json!({"media_id":id})).await?;
        assert_eq!(regions["regions"][0]["enabled"], false);
        assert_eq!(regions["regions"][0]["prompt"], "saved edit");
        assert_eq!(std::fs::read(sidecar)?, saved);
        assert_eq!(std::fs::read(crate::media::sidecar_path(&bad))?, b"invalid");
        Ok(())
    }

    #[tokio::test]
    async fn batch_aliases_geometry_and_rejection_without_writes() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let engine = Engine::with_config(AppConfig::default());
        let source = dir.path().join("strip.png");
        let image = image::GrayImage::from_fn(160,160, |x,y| {
            image::Luma([if (30..120).contains(&x) && (0..12).contains(&(y as i32-x as i32/2-20)) {5} else {175}])
        });
        image.save(&source)?;
        let id = engine.add_paths(std::slice::from_ref(&source))?.media[0].id.clone();
        let sidecar = crate::media::sidecar_path(&source);
        let args = json!({"media_id":id,"bbox":{"x":15,"y":15,"width":130,"height":100}});
        let preview = call_tool(&engine,"refine_region",args).await?;
        assert_eq!(preview["suggestions"].as_array().unwrap().len(),1);
        assert!(!sidecar.exists());
        let polygon = &preview["suggestions"][0]["polygon"];
        let r = call_tool(&engine,"add_region",json!({"media_id":id,"polygon":polygon})).await?;
        assert_eq!(r["region"]["short_id"],"R01");
        assert_eq!(r["region"]["bbox"],preview["suggestions"][0]["bbox"]);
        let mask = engine.effective_mask(&id)?;
        assert_eq!(mask[(48,48)][0],255);
        assert_eq!(mask[(48,73)][0],0);
        let first = &r["region"]["id"];
        let batch = |item:Value| json!({"media_id":id,"edits":[{"region_id":"R01","patch":{"enabled":false}},item]});
        let original = std::fs::read(&sidecar)?;
        for bad in [
            json!({"region_id":first,"patch":{"label":"duplicate"}}),
            json!({"region_id":"R02","patch":{"label":"not issued"}}),
            json!({"region_id":"R01","patch":{"enabeld":true}}),
            json!({"add":{"polygon":[[0,0],[1,1],[9,9]]}}),
            json!({"add":{"polygon":[[0,0],[1,1],[0,160]]}}),
            json!({"add":{"polygon":[[0,0],[4294967295u32,1],[0,1]]}}),
            json!({"add":{}}),
        ] {
            assert!(call_tool(&engine,"update_regions_batch",batch(bad)).await.is_err());
            assert_eq!(std::fs::read(&sidecar)?,original);
            assert!(engine.get_regions(&id)?[0].enabled);
        }
        let second = json!({"add":{"polygon":[[0,0],[42,3],[15,5]]}});
        let ok = call_tool(&engine,"update_regions_batch",batch(second)).await?;
        assert_eq!(ok["regions"][0]["enabled"],false);
        assert_eq!(ok["regions"][1]["short_id"],"R02");
        assert_eq!(ok["regions"][1]["bbox"]["width"],43);
        call_tool(&engine,"remove_region",json!({"media_id":id,"region_id":"R01"})).await?;
        let edit = |key:&str|json!({"media_id":id,"region_id":key,"patch":{"polygon":[[7,3],[7,10],[14,2]]}});
        assert!(call_tool(&engine,"update_region",edit("R01")).await.is_err());
        let updated = call_tool(&engine,"update_region",edit("R02")).await?;
        assert_eq!(updated["region"]["bbox"],json!({"x":7,"y":2,"width":8,"height":9}));
        engine.add_paths(&[source])?;
        let listed = call_tool(&engine,"get_regions",json!({"media_id":id})).await?;
        assert_eq!(listed["regions"][0]["short_id"],"R02");
        assert_eq!(listed["regions"][0]["id"],ok["regions"][1]["id"]);
        let fresh = Engine::with_config(AppConfig::default());
        fresh.add_paths(&[dir.path().join("strip.png")])?;
        let rows = call_tool(&fresh,"get_regions",json!({"media_id":id,"compact":true})).await?;
        assert_eq!(rows["regions"][0]["id"], listed["regions"][0]["id"]);
        assert_eq!(rows["regions"][0]["has_polygon"], true);
        let batch = json!({"media_id":id,"compact":true,"edits":[
            {"add":{"bbox":{"x":2,"y":2,"width":8,"height":3},"enabled":false}}
        ]});
        let reply = call_tool(&fresh,"update_regions_batch",batch).await?;
        assert_eq!(reply["count"], 1);
        assert_eq!(reply["total_count"], 2);
        assert_eq!(reply["enabled_count"], 1);
        assert_eq!(reply["regions"][0]["enabled"], false);
        let empty = call_tool(&fresh,"refine_region",json!({"media_id":id,
            "bbox":{"x":0,"y":0,"width":15,"height":15}})).await?;
        assert_eq!(empty["reason"], "no_solid_strip");
        Ok(())
    }

    #[tokio::test]
    async fn reject_broad_manual_edit_and_keep_jpeg_gap_exact_in_auto_png() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut cfg = AppConfig::default();
        cfg.qwen.backend = "fill".into();
        let engine = Engine::with_config(cfg);
        let source = dir.path().join("strips.jpg");
        image::GrayImage::from_fn(160, 96, |x, y| {
            let ink = (16..144).contains(&x) && ((36..42).contains(&y) || (48..54).contains(&y));
            image::Luma([if ink { 0 } else { 190 }])
        }).save(&source)?;
        let id = engine.add_paths(std::slice::from_ref(&source))?.media[0].id.clone();
        let args = json!({"media_id":id});
        let rect = |y, height| json!({"x":16,"y":y,"width":128,"height":height});
        let draft = call_tool(&engine, "add_region", json!({
            "media_id":id, "bbox":rect(32,26), "enabled":false
        })).await?;
        assert_eq!(draft["region"]["enabled"], false);
        let key = &draft["region"]["short_id"];
        call_tool(&engine, "update_region", json!({
            "media_id":id,"region_id":key,"patch":{"enabled":true}
        })).await?;
        let plan = call_tool(&engine, "preview_plan", args.clone()).await?;
        assert_eq!(plan["mask_check"]["reason"], "manual_mask_covers_contrasting_detail");
        let failed = call_tool(&engine, "inpaint_media", args.clone()).await.unwrap_err();
        assert!(format!("{failed:#}").contains("broad manual mask"));
        let out = dir.path().join("strips_decensored.png");
        assert!(!out.exists());
        call_tool(&engine, "update_regions_batch", json!({"media_id":id,"edits":[
            {"region_id":key,"patch":{"enabled":false}},
            {"add":{"bbox":rect(36,6),"enabled":true}}, {"add":{"bbox":rect(48,6)}}
        ]})).await?;
        let plan = call_tool(&engine, "preview_plan", args.clone()).await?;
        assert_eq!(plan["mask_check"]["manual_pixels"], 128 * 12);
        assert!(plan["mask_check"]["blocked_at"].is_null());
        call_tool(&engine, "inpaint_media", args).await?;
        let original = crate::media::decode_image(&source)?.into_rgb8();
        let result = crate::media::decode_image(&out)?.into_rgb8();
        assert_eq!(original.dimensions(), result.dimensions());
        let mask = engine.effective_mask(&id)?;
        assert_ne!(original, result);
        for (x, y, px) in original.enumerate_pixels() {
            if mask[(x,y)][0] == 0 || (42..48).contains(&y) {
                assert_eq!(*px, result[(x,y)], "changed at {x},{y}");
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn result_history_keeps_annotations_and_mask_with_output() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut cfg = AppConfig::default();
        cfg.qwen.backend = "fill".into();
        let engine = Engine::with_config(cfg);
        let source = dir.path().join("page.png");
        let mut page = image::GrayImage::from_pixel(96, 96, image::Luma([185]));
        page.put_pixel(35, 35, image::Luma([10]));
        page.save(&source)?;
        let id = engine.add_paths(&[source])?.media[0].id.clone();
        let request = json!({"media_id":id,"bbox":{"x":20,"y":20,"width":50,"height":50},
            "polygon":[[20,20],[69,20],[20,69]]});
        let region = call_tool(&engine, "add_region", request).await?["region"]["id"].clone();
        let args = json!({"media_id":id,"detectors":[]});
        let saved = call_tool(&engine, "inpaint_media", args.clone()).await?;
        let version = saved["version_id"].as_str().expect("auto snapshot");
        assert!(saved["artifact_score"].is_number());
        let before = engine.effective_mask(&id)?;
        let output = engine.get_media(&id)?.output_path.unwrap();
        let bytes = std::fs::read(&output)?;
        call_tool(&engine, "update_region", json!({"media_id":id,"region_id":region,"patch":{"polygon":[]}})).await?;
        let qa = call_tool(&engine,"inspect_artifacts",args.clone()).await?;
        assert_eq!(qa["version_id"],version);
        assert_eq!(qa["mask_pixels"],crate::mask::count_nonzero(&before));
        let view = call_tool(&engine, "render_comparison", json!({"media_id":id,"detectors":[],"bbox":{"x":20,"y":20,"width":40,"height":35}})).await?;
        assert_eq!(view["version_id"],version);
        assert_eq!(view["mask_pixels"],qa["mask_pixels"]);
        let path = view["comparison"]["output"].as_str().unwrap();
        assert_eq!(image::image_dimensions(path)?, (80,70));
        std::fs::remove_file(path)?;
        image::GrayImage::new(96,96).save(&output)?;
        let diff = call_tool(&engine, "compare_results", json!({"media_id":id,"left_id":version,"detectors":[]})).await?;
        assert_ne!(diff["left"]["mask_pixels"],diff["right"]["mask_pixels"]);
        assert!(diff["math_delta_right_minus_left"].as_f64().unwrap() > 0.);
        let restored = call_tool(&engine, "restore_result", json!({"media_id":id,"version_id":version})).await?;
        assert!(restored["previous_id"].is_string());
        assert_eq!(before,engine.effective_mask(&id)?);
        assert_eq!(bytes,std::fs::read(output)?);
        let qa = call_tool(&engine, "render_artifact_overlay",args.clone()).await?;
        assert!(std::path::Path::new(qa["overlay_path"].as_str().unwrap()).is_file());
        assert_eq!(call_tool(&engine,"list_results",args).await?["versions"].as_array().unwrap().len(),2);
        assert_eq!(engine.add_paths(&[dir.path().to_owned()])?.media.len(),1);
        Ok(())
    }

    #[test]
    fn tool_definitions_include_export_and_overlay_extensions() {
        let tools = tool_definitions();
        let names: Vec<&str> = tools
            .iter()
            .filter_map(|tool| tool.get("name").and_then(Value::as_str))
            .collect();
        for expected in ["set_export_dir", "export_outputs", "render_overlay"] {
            assert!(names.contains(&expected), "missing MCP tool {expected}");
        }
        assert_eq!(names.len(), 43);
        let render = tools
            .iter()
            .find(|tool| tool["name"] == "render_overlay")
            .unwrap();
        let properties = &render["inputSchema"]["properties"];
        assert!(properties.get("region_id").is_some(), "render_overlay must accept region_id");
    }
}