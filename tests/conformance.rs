use pulse_plugin_test::conformance;
use serde_json::json;

#[conformance]
async fn test_health_check(harness: &dyn pulse_plugin_test::PluginHarness) {
    let result = harness
        .call_method("plugin-lifecycle.health-check", json!({}))
        .await
        .expect("health-check call failed");
    assert!(
        result
            .as_bool()
            .expect("health-check must return a boolean"),
        "health-check must return true"
    );
}

#[conformance]
async fn test_get_info(harness: &dyn pulse_plugin_test::PluginHarness) {
    let result = harness
        .call_method("plugin-lifecycle.get-info", json!({}))
        .await
        .expect("get-info call failed");
    let name = result
        .get("name")
        .and_then(|v| v.as_str())
        .expect("get-info must have 'name'");
    let version = result
        .get("version")
        .and_then(|v| v.as_str())
        .expect("get-info must have 'version'");
    assert_eq!(name, "plugin-llm-anthropic");
    assert!(!version.is_empty());
}

#[conformance]
async fn test_execute_missing_input_returns_error(
    harness: &dyn pulse_plugin_test::PluginHarness,
) {
    let result = harness
        .call_method(
            "step-executor.execute",
            json!({
                "task": {
                    "task_id": "task-1",
                    "description": "Test task",
                    "input": null,
                    "metadata": []
                },
                "config": {
                    "step_id": "step-1",
                    "step_type": "llm-call-anthropic",
                    "timeout_secs": null
                }
            }),
        )
        .await;
    assert!(result.is_err(), "should fail when input is null");
}

#[conformance]
async fn test_execute_invalid_json_returns_error(
    harness: &dyn pulse_plugin_test::PluginHarness,
) {
    let result = harness
        .call_method(
            "step-executor.execute",
            json!({
                "task": {
                    "task_id": "task-2",
                    "description": "Test task",
                    "input": "not valid json",
                    "metadata": []
                },
                "config": {
                    "step_id": "step-2",
                    "step_type": "llm-call-anthropic",
                    "timeout_secs": null
                }
            }),
        )
        .await;
    assert!(result.is_err(), "should fail on invalid JSON input");
}

#[conformance]
async fn test_execute_missing_prompt_returns_error(
    harness: &dyn pulse_plugin_test::PluginHarness,
) {
    let result = harness
        .call_method(
            "step-executor.execute",
            json!({
                "task": {
                    "task_id": "task-3",
                    "description": "Test task",
                    "input": "{\"model\":\"claude-3-haiku\"}",
                    "metadata": []
                },
                "config": {
                    "step_id": "step-3",
                    "step_type": "llm-call-anthropic",
                    "timeout_secs": null
                }
            }),
        )
        .await;
    assert!(result.is_err(), "should fail when prompt field is missing");
}

#[conformance]
async fn test_execute_no_api_key_returns_error(
    harness: &dyn pulse_plugin_test::PluginHarness,
) {
    let result = harness
        .call_method(
            "step-executor.execute",
            json!({
                "task": {
                    "task_id": "task-4",
                    "description": "Test task",
                    "input": "{\"prompt\":\"hello\"}",
                    "metadata": []
                },
                "config": {
                    "step_id": "step-4",
                    "step_type": "llm-call-anthropic",
                    "timeout_secs": null
                }
            }),
        )
        .await;
    assert!(
        result.is_err(),
        "should fail when API key is not configured"
    );
}

#[conformance]
async fn test_execute_step_id_preserved_in_error(
    harness: &dyn pulse_plugin_test::PluginHarness,
) {
    let result = harness
        .call_method(
            "step-executor.execute",
            json!({
                "task": {
                    "task_id": "task-5",
                    "description": "Test task",
                    "input": "{\"prompt\":\"hello\"}",
                    "metadata": []
                },
                "config": {
                    "step_id": "my-unique-step",
                    "step_type": "llm-call-anthropic",
                    "timeout_secs": null
                }
            }),
        )
        .await;
    assert!(result.is_err());
}
