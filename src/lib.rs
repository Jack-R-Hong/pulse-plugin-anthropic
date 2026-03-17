#![forbid(unsafe_code)]
//! Anthropic LLM Plugin — Pattern B (WIT + Host HTTP)
//!
//! Executes LLM calls against Anthropic's Messages API via host HTTP proxy.
//! No direct network access — all HTTP goes through the host's `http-request`
//! function with domain-level security policy enforcement.

use pulse_plugin_sdk::error::WitPluginError;
use pulse_plugin_sdk::host;
use pulse_plugin_sdk::host_types::HttpRequestConfig;
use pulse_plugin_sdk::wit_traits::{PluginLifecycle, StepExecutorPlugin};
use pulse_plugin_sdk::wit_types::{PluginInfo, StepConfig, StepResult, TaskInput};
use serde::{Deserialize, Serialize};

const DEFAULT_MAX_TOKENS: u32 = 4096;
const DEFAULT_MODEL: &str = "claude-3-5-sonnet-20241022";
const API_URL: &str = "https://api.anthropic.com/v1/messages";
const API_VERSION: &str = "2023-06-01";
const REQUEST_TIMEOUT_MS: u32 = 30_000;

#[derive(Debug, Deserialize)]
struct LlmParams {
    prompt: String,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    system_prompt: Option<String>,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    temperature: Option<f64>,
}

#[derive(Debug, Serialize)]
struct AnthropicRequest {
    model: String,
    max_tokens: u32,
    messages: Vec<AnthropicMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
}

#[derive(Debug, Serialize)]
struct AnthropicMessage {
    role: String,
    content: String,
}

#[derive(Default)]
pub struct LlmAnthropicPlugin;

impl PluginLifecycle for LlmAnthropicPlugin {
    fn get_info(&self) -> PluginInfo {
        PluginInfo::new("plugin-llm-anthropic", env!("CARGO_PKG_VERSION"))
            .with_description("Anthropic LLM calls via host HTTP proxy")
    }

    fn health_check(&self) -> bool {
        true
    }
}

impl StepExecutorPlugin for LlmAnthropicPlugin {
    fn execute(&self, task: TaskInput, config: StepConfig) -> Result<StepResult, WitPluginError> {
        let params = parse_params(&task)?;
        let api_key = get_api_key()?;
        let body = build_request_body(&params);
        let body_bytes = serde_json::to_vec(&body)
            .map_err(|e| WitPluginError::internal(format!("failed to serialize request: {e}")))?;

        let http_config = HttpRequestConfig::post(API_URL, body_bytes)
            .with_header("x-api-key", &api_key)
            .with_header("anthropic-version", API_VERSION)
            .with_header("content-type", "application/json")
            .with_timeout_ms(REQUEST_TIMEOUT_MS);

        let response = host::http_request(http_config)?;

        parse_response(&response.body, &config.step_id)
    }
}

fn parse_params(task: &TaskInput) -> Result<LlmParams, WitPluginError> {
    let input_str = task
        .input
        .as_deref()
        .ok_or_else(|| WitPluginError::invalid_input("task input is required for LLM call"))?;

    serde_json::from_str(input_str)
        .map_err(|e| WitPluginError::invalid_input(format!("failed to parse LLM parameters: {e}")))
}

fn get_api_key() -> Result<String, WitPluginError> {
    host::get_config("anthropic_api_key").ok_or_else(|| {
        WitPluginError::new("AUTH_ERROR", "anthropic_api_key not configured in host")
    })
}

fn build_request_body(params: &LlmParams) -> AnthropicRequest {
    let model = params.model.as_deref().unwrap_or(DEFAULT_MODEL).to_string();

    let max_tokens = params.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS);

    AnthropicRequest {
        model,
        max_tokens,
        messages: vec![AnthropicMessage {
            role: "user".to_string(),
            content: params.prompt.clone(),
        }],
        system: params.system_prompt.clone(),
        temperature: params.temperature,
    }
}

fn parse_response(body: &[u8], step_id: &str) -> Result<StepResult, WitPluginError> {
    let body_str = std::str::from_utf8(body)
        .map_err(|_| WitPluginError::internal("response body is not valid UTF-8"))?;

    let response: serde_json::Value = serde_json::from_str(body_str)
        .map_err(|e| WitPluginError::internal(format!("failed to parse response JSON: {e}")))?;

    if let Some(error) = response.get("error") {
        let error_type = error
            .get("type")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown");
        let error_msg = error
            .get("message")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown error");

        let code = match error_type {
            "authentication_error" => "AUTH_ERROR",
            "rate_limit_error" => "RATE_LIMITED",
            "overloaded_error" => "PROVIDER_ERROR",
            "invalid_request_error" => "INVALID_REQUEST",
            _ => "PROVIDER_ERROR",
        };
        return Err(WitPluginError::new(code, error_msg));
    }

    let text = response
        .get("content")
        .and_then(|c| c.as_array())
        .and_then(|arr| arr.first())
        .and_then(|block| block.get("text"))
        .and_then(|t| t.as_str())
        .ok_or_else(|| WitPluginError::internal("response missing content[0].text"))?;

    let input_tokens = response
        .get("usage")
        .and_then(|u| u.get("input_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let output_tokens = response
        .get("usage")
        .and_then(|u| u.get("output_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);

    let model = response
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown");

    let content = serde_json::json!({
        "text": text,
        "provider": "anthropic",
        "model": model,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens
        }
    })
    .to_string();

    Ok(StepResult::success(step_id, 0).with_content(content))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_params_minimal() {
        let task = TaskInput::new("t1", "test").with_input(r#"{"prompt":"hello"}"#);
        let params = parse_params(&task).expect("should parse");
        assert_eq!(params.prompt, "hello");
        assert!(params.model.is_none());
        assert!(params.system_prompt.is_none());
        assert!(params.max_tokens.is_none());
        assert!(params.temperature.is_none());
    }

    #[test]
    fn parse_params_full() {
        let task = TaskInput::new("t1", "test").with_input(
            r#"{"prompt":"hello","model":"claude-3-opus","system_prompt":"Be helpful","max_tokens":100,"temperature":0.5}"#,
        );
        let params = parse_params(&task).expect("should parse");
        assert_eq!(params.prompt, "hello");
        assert_eq!(params.model.as_deref(), Some("claude-3-opus"));
        assert_eq!(params.system_prompt.as_deref(), Some("Be helpful"));
        assert_eq!(params.max_tokens, Some(100));
        assert_eq!(params.temperature, Some(0.5));
    }

    #[test]
    fn parse_params_missing_input_returns_error() {
        let task = TaskInput::new("t1", "test");
        let err = parse_params(&task).unwrap_err();
        assert_eq!(err.code, "invalid_input");
    }

    #[test]
    fn parse_params_invalid_json_returns_error() {
        let task = TaskInput::new("t1", "test").with_input("not json");
        let err = parse_params(&task).unwrap_err();
        assert_eq!(err.code, "invalid_input");
    }

    #[test]
    fn build_request_body_defaults() {
        let params = LlmParams {
            prompt: "hello".to_string(),
            model: None,
            system_prompt: None,
            max_tokens: None,
            temperature: None,
        };
        let body = build_request_body(&params);
        assert_eq!(body.model, DEFAULT_MODEL);
        assert_eq!(body.max_tokens, DEFAULT_MAX_TOKENS);
        assert_eq!(body.messages.len(), 1);
        assert_eq!(body.messages[0].role, "user");
        assert_eq!(body.messages[0].content, "hello");
        assert!(body.system.is_none());
        assert!(body.temperature.is_none());
    }

    #[test]
    fn build_request_body_with_system() {
        let params = LlmParams {
            prompt: "hello".to_string(),
            model: Some("claude-3-opus".to_string()),
            system_prompt: Some("Be concise".to_string()),
            max_tokens: Some(200),
            temperature: Some(0.7),
        };
        let body = build_request_body(&params);
        assert_eq!(body.model, "claude-3-opus");
        assert_eq!(body.max_tokens, 200);
        assert_eq!(body.system.as_deref(), Some("Be concise"));
        assert_eq!(body.temperature, Some(0.7));
    }

    #[test]
    fn parse_response_success() {
        let body = serde_json::json!({
            "content": [{"type": "text", "text": "Hello world"}],
            "model": "claude-3-5-sonnet-20241022",
            "usage": {"input_tokens": 10, "output_tokens": 5}
        });
        let bytes = serde_json::to_vec(&body).expect("serialize");
        let result = parse_response(&bytes, "step-1").expect("should succeed");
        assert_eq!(result.step_id, "step-1");
        assert_eq!(result.status, "success");
        let content: serde_json::Value =
            serde_json::from_str(result.content.as_deref().expect("has content"))
                .expect("content is json");
        assert_eq!(content["text"].as_str(), Some("Hello world"));
        assert_eq!(content["provider"].as_str(), Some("anthropic"));
        assert_eq!(content["usage"]["input_tokens"].as_u64(), Some(10));
        assert_eq!(content["usage"]["output_tokens"].as_u64(), Some(5));
    }

    #[test]
    fn parse_response_auth_error() {
        let body = serde_json::json!({
            "type": "error",
            "error": {"type": "authentication_error", "message": "invalid api key"}
        });
        let bytes = serde_json::to_vec(&body).expect("serialize");
        let err = parse_response(&bytes, "step-1").unwrap_err();
        assert_eq!(err.code, "AUTH_ERROR");
        assert!(err.message.contains("invalid api key"));
    }

    #[test]
    fn parse_response_rate_limit() {
        let body = serde_json::json!({
            "type": "error",
            "error": {"type": "rate_limit_error", "message": "too many requests"}
        });
        let bytes = serde_json::to_vec(&body).expect("serialize");
        let err = parse_response(&bytes, "step-1").unwrap_err();
        assert_eq!(err.code, "RATE_LIMITED");
    }

    #[test]
    fn parse_response_missing_content() {
        let body = serde_json::json!({"usage": {}});
        let bytes = serde_json::to_vec(&body).expect("serialize");
        let err = parse_response(&bytes, "step-1").unwrap_err();
        assert_eq!(err.code, "internal");
    }

    #[test]
    fn parse_response_invalid_utf8() {
        let bytes = vec![0xFF, 0xFE];
        let err = parse_response(&bytes, "step-1").unwrap_err();
        assert_eq!(err.code, "internal");
    }

    #[test]
    fn get_info_correct() {
        let plugin = LlmAnthropicPlugin;
        let info = plugin.get_info();
        assert_eq!(info.name, "plugin-llm-anthropic");
        assert!(!info.version.is_empty());
    }

    #[test]
    fn health_check_returns_true() {
        let plugin = LlmAnthropicPlugin;
        assert!(plugin.health_check());
    }
}
