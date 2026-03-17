#![forbid(unsafe_code)]

use plugin_llm_anthropic::LlmAnthropicPlugin;

pulse_plugin_sdk::main!(LlmAnthropicPlugin as StepExecutorPlugin);
