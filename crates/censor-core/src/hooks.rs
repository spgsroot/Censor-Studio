use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::{
    prompt::TemplateVars,
    types::{AppConfig, Event, now_millis, now_secs},
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HookResult {
    pub event: String,
    pub hook_index: usize,
    pub command: String,
    pub success: bool,
    pub exit_code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
    pub error: Option<String>,
    pub duration_ms: u128,
}

/// Simple wildcard matcher supporting `*` and `?`.
pub fn event_matches(pattern: &str, event: &str) -> bool {
    let pattern = pattern.trim();
    if pattern == "*" || pattern == event {
        return true;
    }
    let p: Vec<char> = pattern.chars().collect();
    let e: Vec<char> = event.chars().collect();
    let mut pi = 0;
    let mut ei = 0;
    let mut star: Option<usize> = None;
    let mut match_after_star = 0;
    while ei < e.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == e[ei]) {
            pi += 1;
            ei += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some(pi);
            match_after_star = ei;
            pi += 1;
        } else if let Some(star_index) = star {
            pi = star_index + 1;
            match_after_star += 1;
            ei = match_after_star;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

pub fn make_event(kind: &str, media_id: Option<String>, data: serde_json::Value) -> Event {
    Event {
        id: uuid::Uuid::new_v4().to_string(),
        ts: now_secs(),
        kind: kind.to_string(),
        media_id,
        data,
    }
}

/// Runs all enabled hooks whose event pattern matches `event`. Hook failures
/// are captured in the returned results and never abort the caller.
pub async fn run_hooks(
    config: &AppConfig,
    event: &str,
    vars: &TemplateVars,
) -> Vec<HookResult> {
    if !config.hooks.enabled {
        return Vec::new();
    }
    let mut results = Vec::new();
    let event_json = vars.to_json().to_string();
    for (index, hook) in config.hooks.hooks.iter().enumerate() {
        if !hook.enabled || !event_matches(&hook.event, event) {
            continue;
        }
        if hook.command.trim().is_empty() {
            results.push(HookResult {
                event: event.to_string(),
                hook_index: index,
                command: String::new(),
                success: false,
                exit_code: None,
                stdout: String::new(),
                stderr: String::new(),
                error: Some("hook command is empty".into()),
                duration_ms: 0,
            });
            continue;
        }
        let started = std::time::Instant::now();
        let program = vars.render(&hook.command);
        let args = vars.render_args(&hook.args);
        let mut command = tokio::process::Command::new(&program);
        command
            .args(&args)
            .env("CENSOR_EVENT", event)
            .env("CENSOR_EVENT_JSON", &event_json)
            .stdin(std::process::Stdio::null())
            .kill_on_drop(true);
        let timeout = Duration::from_secs(hook.timeout_secs.max(1));
        match tokio::time::timeout(timeout, command.output()).await {
            Err(_) => results.push(HookResult {
                event: event.to_string(),
                hook_index: index,
                command: format!("{program} {}", args.join(" ")),
                success: false,
                exit_code: None,
                stdout: String::new(),
                stderr: String::new(),
                error: Some(format!("timed out after {}s", timeout.as_secs())),
                duration_ms: started.elapsed().as_millis(),
            }),
            Ok(Err(error)) => results.push(HookResult {
                event: event.to_string(),
                hook_index: index,
                command: format!("{program} {}", args.join(" ")),
                success: false,
                exit_code: None,
                stdout: String::new(),
                stderr: String::new(),
                error: Some(error.to_string()),
                duration_ms: started.elapsed().as_millis(),
            }),
            Ok(Ok(output)) => {
                let success = output.status.success();
                let exit_code = output.status.code();
                let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
                let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
                if !success {
                    tracing::warn!(
                        event,
                        hook_index = index,
                        exit_code,
                        stderr = %stderr.chars().take(500).collect::<String>(),
                        "hook failed"
                    );
                }
                results.push(HookResult {
                    event: event.to_string(),
                    hook_index: index,
                    command: format!("{program} {}", args.join(" ")),
                    success,
                    exit_code,
                    stdout,
                    stderr,
                    error: (!success).then(|| format!("hook exited with {}", exit_code.unwrap_or(-1))),
                    duration_ms: started.elapsed().as_millis(),
                });
            }
        }
    }
    results
}

/// Builds event variables for hooks: the event kind/id/timestamp plus every
/// key of the data object flattened to string placeholders.
pub fn event_vars(event: &Event) -> TemplateVars {
    let mut vars = TemplateVars::new();
    vars.insert("event", &event.kind);
    vars.insert("event_id", &event.id);
    vars.insert("ts", event.ts.to_string());
    vars.insert("timestamp", (event.ts as u128 * 1000).to_string());
    if let Some(media_id) = &event.media_id {
        vars.insert("media_id", media_id);
    }
    vars.insert("data", event.data.to_string());
    if let Some(map) = event.data.as_object() {
        for (key, value) in map {
            match value {
                serde_json::Value::String(text) => {
                    vars.insert(key.clone(), text.clone());
                }
                serde_json::Value::Null => {}
                other => {
                    vars.insert(key.clone(), other.to_string());
                }
            }
        }
    }
    vars
}

pub fn elapsed_ms(started_millis: u128) -> u128 {
    now_millis().saturating_sub(started_millis)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wildcard_matching() {
        assert!(event_matches("*", "media.scanned"));
        assert!(event_matches("detect.*", "detect.finished"));
        assert!(event_matches("*.finished", "detect.finished"));
        assert!(event_matches("inpaint.before", "inpaint.before"));
        assert!(!event_matches("detect.*", "inpaint.before"));
        assert!(event_matches("job.?one", "job.done"));
    }
}
