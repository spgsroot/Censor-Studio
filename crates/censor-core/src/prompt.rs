use std::collections::HashMap;

use serde_json::Value;

/// Placeholder map shared by hook arguments, command backends and ComfyUI
/// workflow templates.
#[derive(Debug, Clone, Default)]
pub struct TemplateVars {
    values: HashMap<String, String>,
}

impl TemplateVars {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, key: impl Into<String>, value: impl Into<String>) -> &mut Self {
        self.values.insert(key.into(), value.into());
        self
    }

    pub fn insert_json(&mut self, key: impl Into<String>, value: &Value) -> &mut Self {
        self.values.insert(key.into(), value.to_string());
        self
    }

    pub fn extend_extra(&mut self, extra: &HashMap<String, Value>) {
        for (key, value) in extra {
            let text = match value {
                Value::String(text) => text.clone(),
                other => other.to_string(),
            };
            self.values.insert(key.clone(), text);
        }
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.values.get(key).map(String::as_str)
    }

    /// Renders both `{name}` and `{{name}}` placeholder styles. Unknown
    /// placeholders are left intact so a missing value is visible to the user.
    /// Values are JSON-escaped so a prompt containing quotes cannot corrupt a
    /// ComfyUI workflow.
    pub fn render(&self, template: &str) -> String {
        let mut out = String::with_capacity(template.len() + 32);
        let bytes = template.as_bytes();
        let mut index = 0;
        while index < bytes.len() {
            let opens_double = bytes[index] == b'{' && bytes.get(index + 1) == Some(&b'{');
            if bytes[index] != b'{' {
                out.push(bytes[index] as char);
                index += 1;
                continue;
            }
            let start = if opens_double { index + 2 } else { index + 1 };
            let Some(end_rel) = template[start..].find('}') else {
                out.push('{');
                index += 1;
                continue;
            };
            let end = start + end_rel;
            let closes_double = opens_double && template[end..].starts_with("}}");
            let key = &template[start..end];
            let close_len = if closes_double {
                2
            } else if opens_double {
                // A single closing brace with double opening is not our syntax.
                out.push('{');
                index += 1;
                continue;
            } else {
                1
            };
            let Some(value) = self.values.get(key.trim()) else {
                out.push('{');
                index += 1;
                continue;
            };
            if is_json_string_context(template, index) {
                let escaped = serde_json::to_string(value).unwrap_or_else(|_| "\"\"".into());
                let escaped = escaped.strip_prefix('"').unwrap_or(&escaped);
                let escaped = escaped.strip_suffix('"').unwrap_or(escaped);
                out.push_str(escaped);
            } else {
                out.push_str(value);
            }
            index = end + close_len;
        }
        out
    }

    pub fn render_args(&self, args: &[String]) -> Vec<String> {
        args.iter().map(|arg| self.render(arg)).collect()
    }

    pub fn to_json(&self) -> Value {
        serde_json::to_value(&self.values).unwrap_or(Value::Null)
    }
}

/// Heuristic: if the placeholder sits inside an odd number of unescaped quotes
/// on the same line, it is inside a JSON string literal and must be escaped.
fn is_json_string_context(template: &str, position: usize) -> bool {
    let before = &template[..position];
    let line_start = before.rfind('\n').map(|index| index + 1).unwrap_or(0);
    let mut quotes = 0usize;
    let mut escaped = false;
    for ch in before[line_start..].chars() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' => escaped = true,
            '"' => quotes += 1,
            _ => {}
        }
    }
    quotes % 2 == 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_both_brace_styles() {
        let mut vars = TemplateVars::new();
        vars.insert("prompt", "a \"quote\"");
        vars.insert("steps", "8");
        let rendered = vars.render("{\"p\": \"{{prompt}}\", \"s\": {steps}}");
        assert_eq!(rendered, "{\"p\": \"a \\\"quote\\\"\", \"s\": 8}");
        // Verify the output is still valid JSON.
        let value: Value = serde_json::from_str(&rendered).unwrap();
        assert_eq!(value["p"], "a \"quote\"");
    }

    #[test]
    fn unknown_placeholders_survive() {
        let vars = TemplateVars::new();
        assert_eq!(vars.render("{unknown}"), "{unknown}");
    }
}
