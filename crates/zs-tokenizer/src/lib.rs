// Copyright (c) 2026 zstep Contributors
// SPDX-License-Identifier: MIT

//! HuggingFace tokenizer, DeepSeek-V4.1 / ChatML chat template renderer, and incremental
//! streaming detokenizer for the `zstep` online serving path.
//!
//! This crate is independent from the SHM data plane: it turns OpenAI-style chat messages
//! into prompt token IDs and turns generated token IDs back into UTF-8 chunks with
//! cross-chunk `stop` string clipping.

#![cfg_attr(not(test), deny(clippy::unwrap_used))]

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Serialize};

pub mod chat;
pub mod qwen4_tools;
pub mod stream;
pub mod structured;
pub mod tools;

pub use chat::{
    ChatMessage, ChatTemplateFormat, ChatTemplateOptions, EncodeSegment, MessageContent,
    ReasoningPiece, ReasoningSplitter, ThinkingMode, normalize_hy4_thinking,
    normalize_qwen4_thinking, render_qwen4_segments, split_reasoning_content,
    split_reasoning_content_for_format,
};
pub use qwen4_tools::{Qwen4ToolChoiceConstraint, Qwen4ToolError, parse_qwen4_tool_calls};
pub use stream::{FinishReason, StreamDecoder, StreamDelta};
pub use structured::{
    CompiledJsonSchema, JsonSchemaConfig, MASK_WORDS, MAX_MASK_VOCAB, ResponseFormat,
    StructuredOutputConstraint, VocabConstraintIndex, parse_response_format,
};
pub use tools::{
    FunctionDefinition, NamedFunctionChoice, NamedToolChoice, ParsedToolOutput, ResolvedToolChoice,
    StreamToolEvent, ToolCall, ToolCallFunction, ToolCallStreamParser, ToolChoice, ToolDefinition,
    parse_tool_calls, parse_tool_calls_with_tools, validate_tools_and_choice,
};

/// Errors surfaced by the tokenizer layer. The HTTP layer maps
/// [`TokenizerError::ContextLengthExceeded`] to `400 context_length_exceeded` and
/// [`TokenizerError::Unsupported`] / [`TokenizerError::Invalid`] to `400 invalid_parameter`.
#[derive(Debug, thiserror::Error)]
pub enum TokenizerError {
    #[error("model directory {path} does not contain tokenizer.json")]
    MissingTokenizerJson { path: PathBuf },
    #[error("failed to load tokenizer.json: {0}")]
    Load(String),
    #[error("failed to tokenize prompt: {0}")]
    Encode(String),
    #[error(
        "requested {requested_total} tokens ({prompt_tokens} prompt + {max_new_tokens} completion) exceeds max_model_len {max_model_len}"
    )]
    ContextLengthExceeded {
        prompt_tokens: usize,
        max_new_tokens: usize,
        requested_total: usize,
        max_model_len: usize,
    },
    #[error("unsupported request feature: {0}")]
    Unsupported(String),
    #[error("invalid request: {0}")]
    Invalid(String),
}

pub type Result<T> = std::result::Result<T, TokenizerError>;

/// Canonical DeepSeek-V4.1 control tokens (must match `encoding/encoding.py`).
pub const BOS_TOKEN: &str = "<｜begin▁of▁sentence｜>";
pub const EOS_TOKEN: &str = "<｜end▁of▁sentence｜>";
pub const SYSTEM_TOKEN: &str = "<｜System｜>";
pub const USER_TOKEN: &str = "<｜User｜>";
pub const ASSISTANT_TOKEN: &str = "<｜Assistant｜>";
pub const LATEST_REMINDER_TOKEN: &str = "<｜latest_reminder｜>";
pub const THINK_START_TOKEN: &str = "<think>";
pub const THINK_END_TOKEN: &str = "</think>";

/// Canonical Tencent HY-V4-Flash (`:opensource`) control tokens (`chat_template.jinja`).
pub const HY_START_TOKEN: &str = "<｜hy_start:opensource｜>";
pub const HY_MIDDLE_TOKEN: &str = "<｜hy_middle:opensource｜>";
pub const HY_END_TOKEN: &str = "<｜hy_end:opensource｜>";
pub const HY_EOT_TOKEN: &str = "<｜hy_EOT｜>";
pub const HY_REASONING_MODE_TOKEN: &str = "<｜reasoning_mode:opensource｜>";
pub const HY_THINK_BEGIN_TOKEN: &str = "<think:opensource>";
pub const HY_THINK_END_TOKEN: &str = "</think:opensource>";
pub const HY_TOOLCALLS_BEGIN_TOKEN: &str = "<tool_calls:opensource>";
pub const HY_TOOLCALLS_END_TOKEN: &str = "</tool_calls:opensource>";
pub const HY_TOOLCALL_BEGIN_TOKEN: &str = "<tool_call:opensource>";
pub const HY_TOOLCALL_END_TOKEN: &str = "</tool_call:opensource>";
pub const HY_ARGKEY_BEGIN_TOKEN: &str = "<arg_key:opensource>";
pub const HY_ARGKEY_END_TOKEN: &str = "</arg_key:opensource>";
pub const HY_ARGVALUE_BEGIN_TOKEN: &str = "<arg_value:opensource>";
pub const HY_ARGVALUE_END_TOKEN: &str = "</arg_value:opensource>";
pub const HY_TOOLRESPONSE_BEGIN_TOKEN: &str = "<tool_response:opensource>";
pub const HY_TOOLRESPONSE_END_TOKEN: &str = "</tool_response:opensource>";

/// Rendered prompt string plus the encoded token IDs for one message list.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EncodedChat {
    pub prompt: String,
    pub token_ids: Vec<u32>,
}

#[derive(Debug, Default, Deserialize)]
struct ModelConfigTextEosProbe {
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    eos_token_id: Option<serde_json::Value>,
}

#[derive(Debug, Default, Deserialize)]
struct ModelConfigEosProbe {
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    eos_token_id: Option<serde_json::Value>,
    #[serde(default)]
    text_config: Option<ModelConfigTextEosProbe>,
    #[serde(default)]
    do_sample: Option<bool>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    top_k: Option<i32>,
}

#[derive(Debug, Default, Deserialize)]
struct TokenizerConfigClassProbe {
    #[serde(default)]
    tokenizer_class: Option<String>,
}

/// Default sampling parameters loaded from `generation_config.json` (when `do_sample != false`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GenerationDefaults {
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: i32,
}

impl Default for GenerationDefaults {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
        }
    }
}

pub fn is_qwen4_model_type(kind: &str) -> bool {
    matches!(
        kind,
        "qwen4" | "qwen4_moe" | "qwen4_moe_text" | "qwen4_exp" | "qwen4_exp_text"
    )
}

pub fn is_hy4_flash_model_type(kind: &str) -> bool {
    matches!(kind, "hy_v4_flash" | "hy_v4_flash_text" | "hy4_flash")
}

fn push_unique_id(dst: &mut Vec<u32>, id: u32) {
    if !dst.contains(&id) {
        dst.push(id);
    }
}

fn collect_eos_from_json_value(dst: &mut Vec<u32>, value: &serde_json::Value) {
    match value {
        serde_json::Value::Number(num) => {
            if let Some(raw) = num.as_u64()
                && let Ok(id) = u32::try_from(raw)
            {
                push_unique_id(dst, id);
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                collect_eos_from_json_value(dst, item);
            }
        }
        _ => {}
    }
}

/// Loaded HuggingFace tokenizer plus model metadata and EOS token IDs.
#[derive(Clone)]
pub struct Tokenizer {
    inner: Arc<tokenizers::Tokenizer>,
    plain_inner: Option<Arc<tokenizers::Tokenizer>>,
    decode_inner: Arc<tokenizers::Tokenizer>,
    eos_ids: Vec<u32>,
    model_type: Option<String>,
    is_qwen4: bool,
    generation_defaults: GenerationDefaults,
    pub model_dir: PathBuf,
    constraint_index: Arc<OnceLock<Arc<VocabConstraintIndex>>>,
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Tokenizer")
            .field("model_dir", &self.model_dir)
            .field("model_type", &self.model_type)
            .field("eos_ids", &self.eos_ids)
            .finish_non_exhaustive()
    }
}

impl Tokenizer {
    /// Load `<model_dir>/tokenizer.json` (falling back to `<model_dir>/tokenizer-compat/tokenizer.json`
    /// for read-only Qwen4 checkpoints) and inspect `config.json` / `generation_config.json`.
    pub fn from_model_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let model_dir = model_dir.as_ref().to_path_buf();
        let root_tokenizer_path = model_dir.join("tokenizer.json");
        let compat_tokenizer_path = model_dir.join("tokenizer-compat").join("tokenizer.json");
        let tokenizer_path = if root_tokenizer_path.is_file() {
            root_tokenizer_path
        } else if compat_tokenizer_path.is_file() {
            compat_tokenizer_path
        } else {
            return Err(TokenizerError::MissingTokenizerJson {
                path: root_tokenizer_path,
            });
        };
        let raw_tok_bytes = std::fs::read(&tokenizer_path)
            .map_err(|error| TokenizerError::Load(error.to_string()))?;
        let inner = tokenizers::Tokenizer::from_bytes(&raw_tok_bytes)
            .map_err(|error| TokenizerError::Load(error.to_string()))?;

        let mut eos_ids = Vec::new();
        let mut model_type = None;
        let mut generation_defaults = GenerationDefaults::default();

        for filename in ["config.json", "generation_config.json"] {
            let path = model_dir.join(filename);
            if let Ok(raw) = std::fs::read_to_string(&path)
                && let Ok(probe) = serde_json::from_str::<ModelConfigEosProbe>(&raw)
            {
                if model_type.is_none() {
                    model_type = probe.model_type.filter(|s| !s.is_empty()).or_else(|| {
                        probe
                            .text_config
                            .as_ref()
                            .and_then(|tc| tc.model_type.clone())
                            .filter(|s| !s.is_empty())
                    });
                }
                if let Some(eos_val) = &probe.eos_token_id {
                    collect_eos_from_json_value(&mut eos_ids, eos_val);
                }
                if let Some(tc) = &probe.text_config
                    && let Some(eos_val) = &tc.eos_token_id
                {
                    collect_eos_from_json_value(&mut eos_ids, eos_val);
                }
                if filename == "generation_config.json" && probe.do_sample != Some(false) {
                    if let Some(temp) = probe.temperature {
                        generation_defaults.temperature = temp;
                    }
                    if let Some(tp) = probe.top_p {
                        generation_defaults.top_p = tp;
                    }
                    if let Some(tk) = probe.top_k {
                        generation_defaults.top_k = tk;
                    }
                }
            }
        }

        let mut is_qwen4 = model_type.as_deref().is_some_and(is_qwen4_model_type);
        if !is_qwen4 {
            let tok_cfg_path = model_dir.join("tokenizer_config.json");
            if let Ok(raw) = std::fs::read_to_string(&tok_cfg_path)
                && let Ok(probe) = serde_json::from_str::<TokenizerConfigClassProbe>(&raw)
                && probe.tokenizer_class.as_deref() == Some("Qwen4Tokenizer")
            {
                is_qwen4 = true;
            }
        }

        for candidate in [
            EOS_TOKEN,
            HY_END_TOKEN,
            HY_EOT_TOKEN,
            "<|im_end|>",
            "<|endoftext|>",
            "</s>",
        ] {
            if let Some(id) = inner.token_to_id(candidate) {
                push_unique_id(&mut eos_ids, id);
            }
        }

        let inner = Arc::new(inner);
        let (plain_inner, decode_inner) = if is_qwen4 {
            let mut plain_json: serde_json::Value = serde_json::from_slice(&raw_tok_bytes)
                .map_err(|err| TokenizerError::Load(err.to_string()))?;
            let mut decode_json = plain_json.clone();
            plain_json["added_tokens"] = serde_json::json!([]);
            if let Some(arr) = decode_json
                .get_mut("added_tokens")
                .and_then(serde_json::Value::as_array_mut)
            {
                for entry in arr {
                    if let Some(content) = entry.get("content").and_then(serde_json::Value::as_str)
                        && matches!(
                            content,
                            "<think>" | "</think>" | "<tool_call>" | "</tool_call>"
                        )
                    {
                        entry["special"] = serde_json::Value::Bool(false);
                    }
                }
            }
            let plain_bytes = serde_json::to_vec(&plain_json)
                .map_err(|err| TokenizerError::Load(err.to_string()))?;
            let decode_bytes = serde_json::to_vec(&decode_json)
                .map_err(|err| TokenizerError::Load(err.to_string()))?;
            let p_tok = tokenizers::Tokenizer::from_bytes(&plain_bytes)
                .map_err(|err| TokenizerError::Load(err.to_string()))?;
            let d_tok = tokenizers::Tokenizer::from_bytes(&decode_bytes)
                .map_err(|err| TokenizerError::Load(err.to_string()))?;
            (Some(Arc::new(p_tok)), Arc::new(d_tok))
        } else {
            (None, Arc::clone(&inner))
        };

        Ok(Self {
            inner,
            plain_inner,
            decode_inner,
            eos_ids,
            model_type,
            is_qwen4,
            generation_defaults,
            model_dir,
            constraint_index: Arc::new(OnceLock::new()),
        })
    }

    pub fn generation_defaults(&self) -> GenerationDefaults {
        self.generation_defaults
    }

    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_ids
    }

    pub fn is_eos(&self, token_id: u32) -> bool {
        self.eos_ids.contains(&token_id)
    }

    pub fn model_type(&self) -> Option<&str> {
        self.model_type.as_deref()
    }

    /// Infer the chat template format when `--tokenizer-mode auto` is active.
    pub fn default_template_format(&self) -> ChatTemplateFormat {
        if self.is_qwen4 {
            return ChatTemplateFormat::Qwen4;
        }
        if self
            .model_type
            .as_deref()
            .is_some_and(is_hy4_flash_model_type)
        {
            return ChatTemplateFormat::HyV4Flash;
        }
        if self.model_type.as_deref() == Some("deepseek_v41") {
            return ChatTemplateFormat::DeepSeekV41;
        }
        if self.model_type.is_none()
            && self.inner.token_to_id(BOS_TOKEN).is_some()
            && self.inner.token_to_id(USER_TOKEN).is_some()
        {
            return ChatTemplateFormat::DeepSeekV41;
        }
        ChatTemplateFormat::ChatMl
    }

    pub fn vocab_size(&self) -> usize {
        if self.is_qwen4 {
            self.inner.get_vocab_size(true).max(248_320)
        } else {
            self.inner.get_vocab_size(true)
        }
    }

    /// Returns `true` if `token_id` is an EOS or special control token.
    pub fn is_special_token(&self, token_id: u32) -> bool {
        (self.is_qwen4 && token_id >= 248_044)
            || self.eos_ids.contains(&token_id)
            || self
                .inner
                .get_added_tokens_decoder()
                .get(&token_id)
                .is_some_and(|tok| tok.special)
    }

    /// Lazily build and cache the vocabulary constraint index for structured decoding.
    pub fn constraint_index(&self) -> Arc<VocabConstraintIndex> {
        Arc::clone(
            self.constraint_index
                .get_or_init(|| Arc::new(VocabConstraintIndex::build(self))),
        )
    }

    /// Encode raw text with added/special tokens enabled in the vocabulary trie.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let encoding = self
            .inner
            .encode(text, false)
            .map_err(|error| TokenizerError::Encode(error.to_string()))?;
        Ok(encoding.get_ids().to_vec())
    }

    /// Encode plain data text without matching any `added_tokens` (prevents control-token
    /// injection on Qwen4, matching `tiktoken` `disallowed_special=()`).
    pub fn encode_plain(&self, text: &str) -> Result<Vec<u32>> {
        let target = self.plain_inner.as_ref().unwrap_or(&self.inner);
        let encoding = target
            .encode(text, false)
            .map_err(|error| TokenizerError::Encode(error.to_string()))?;
        Ok(encoding.get_ids().to_vec())
    }

    /// Decode a token sequence with EOS/control tokens filtered out (preserving `<think>`,
    /// `</think>`, `<tool_call>`, and `</tool_call>` on Qwen4).
    pub fn decode(&self, token_ids: &[u32]) -> String {
        if self.is_qwen4 && token_ids.iter().any(|id| self.eos_ids.contains(id)) {
            let filtered: Vec<u32> = token_ids
                .iter()
                .copied()
                .filter(|id| !self.eos_ids.contains(id))
                .collect();
            return self
                .decode_inner
                .decode(&filtered, true)
                .unwrap_or_default();
        }
        self.decode_inner
            .decode(token_ids, true)
            .unwrap_or_default()
    }

    /// Decode a single token ID with special tokens preserved (for logprobs formatting).
    pub fn decode_single_token(&self, token_id: u32) -> (String, Vec<u8>) {
        if let Ok(text) = self.inner.decode(&[token_id], false) {
            let bytes = text.as_bytes().to_vec();
            (text, bytes)
        } else if let Some(token_str) = self.inner.id_to_token(token_id) {
            let bytes = token_str.as_bytes().to_vec();
            (token_str, bytes)
        } else {
            (String::new(), Vec::new())
        }
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    /// Render the prompt string for `messages` (no tokenizer round-trip).
    pub fn render_chat(
        &self,
        messages: &[ChatMessage],
        options: &ChatTemplateOptions,
    ) -> Result<String> {
        chat::render_chat(messages, options)
    }

    /// Render + encode a chat request.
    pub fn encode_chat(
        &self,
        messages: &[ChatMessage],
        options: &ChatTemplateOptions,
    ) -> Result<EncodedChat> {
        if options.format == ChatTemplateFormat::Qwen4 {
            let segs = chat::render_qwen4_segments(messages, options)?;
            let mut prompt = String::new();
            let mut token_ids = Vec::new();
            for seg in segs {
                if seg.text.is_empty() {
                    continue;
                }
                prompt.push_str(&seg.text);
                if seg.allow_special {
                    token_ids.extend(self.encode(&seg.text)?);
                } else {
                    token_ids.extend(self.encode_plain(&seg.text)?);
                }
            }
            return Ok(EncodedChat { prompt, token_ids });
        }
        let prompt = chat::render_chat(messages, options)?;
        let token_ids = self.encode(&prompt)?;
        Ok(EncodedChat { prompt, token_ids })
    }

    /// Enforce `prompt + max_new_tokens <= max_model_len` before admitting a request.
    pub fn validate_lengths(
        &self,
        prompt_tokens: usize,
        max_new_tokens: usize,
        max_model_len: usize,
    ) -> Result<()> {
        if prompt_tokens == 0 {
            return Err(TokenizerError::Invalid(
                "prompt must not be empty".to_owned(),
            ));
        }
        let requested_total = prompt_tokens.saturating_add(max_new_tokens);
        if requested_total > max_model_len {
            return Err(TokenizerError::ContextLengthExceeded {
                prompt_tokens,
                max_new_tokens,
                requested_total,
                max_model_len,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/deepseek_v41_golden.json")
    }

    fn model_dir() -> Option<PathBuf> {
        std::env::var_os("ZSTEP_TOKENIZER_MODEL_DIR").map(PathBuf::from)
    }

    #[test]
    fn renders_deepseek_prompt_frames_without_model() {
        let messages = vec![
            ChatMessage::system("You are a helpful assistant."),
            ChatMessage::user("Capital of France?"),
        ];
        let prompt = chat::render_chat(&messages, &ChatTemplateOptions::chat()).expect("render");
        assert_eq!(
            prompt,
            "<｜begin▁of▁sentence｜><｜System｜>You are a helpful assistant.<｜User｜>Capital of France?<｜Assistant｜></think>"
        );
    }

    #[test]
    fn renders_chatml_prompt_frames_for_qwen35() {
        let messages = vec![
            ChatMessage::system("You are helpful."),
            ChatMessage::user("Hello!"),
        ];
        let options = ChatTemplateOptions::for_format(ChatTemplateFormat::ChatMl);
        let prompt = chat::render_chat(&messages, &options).expect("render chatml");
        assert_eq!(
            prompt,
            "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHello!<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn loads_eos_ids_and_model_type_from_config_json() {
        let dir = std::env::temp_dir().join(format!("zstep_tok_cfg_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        std::fs::write(
            dir.join("tokenizer.json"),
            r#"{
              "version": "1.0",
              "truncation": null,
              "padding": null,
              "added_tokens": [
                {"id": 151644, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 151645, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
              ],
              "normalizer": null,
              "pre_tokenizer": {"type": "Whitespace"},
              "post_processor": null,
              "decoder": null,
              "model": {
                "type": "WordLevel",
                "vocab": {"[UNK]": 0, "hello": 1, "<|im_start|>": 151644, "<|im_end|>": 151645},
                "unk_token": "[UNK]"
              }
            }"#,
        )
        .expect("write tokenizer.json");
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type": "qwen3_5_moe", "eos_token_id": [151645, 151643]}"#,
        )
        .expect("write config.json");

        let tok = Tokenizer::from_model_dir(&dir).expect("load");
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(tok.model_type(), Some("qwen3_5_moe"));
        assert_eq!(tok.default_template_format(), ChatTemplateFormat::ChatMl);
        assert!(tok.is_eos(151645));
        assert!(tok.is_eos(151643));
    }

    #[test]
    fn golden_prompt_strings_match_reference_fixture() {
        let raw = std::fs::read_to_string(fixture_path()).expect("golden fixture");
        let cases: Vec<serde_json::Value> = serde_json::from_str(&raw).expect("valid json");
        assert!(cases.len() >= 4);
        for case in cases {
            let messages: Vec<ChatMessage> =
                serde_json::from_value(case["messages"].clone()).expect("messages");
            let mode = match case["thinking_mode"].as_str().expect("mode") {
                "thinking" => ThinkingMode::Thinking,
                _ => ThinkingMode::Chat,
            };
            let options = ChatTemplateOptions {
                thinking_mode: mode,
                reasoning_effort: case["reasoning_effort"].as_str().map(str::to_owned),
                ..ChatTemplateOptions::default()
            };
            let prompt = chat::render_chat(&messages, &options).expect("render");
            assert_eq!(
                prompt,
                case["prompt"].as_str().expect("prompt"),
                "case {} prompt mismatch",
                case["name"]
            );
        }
    }

    /// Token-ID parity against the HF reference. Requires the model directory:
    /// `ZSTEP_TOKENIZER_MODEL_DIR=/models/DeepSeek-V4.1-Flash cargo test -p zs-tokenizer`.
    #[test]
    fn golden_token_ids_match_reference_fixture() {
        let Some(dir) = model_dir() else {
            return;
        };
        let tokenizer = Tokenizer::from_model_dir(&dir).expect("load tokenizer");
        let raw = std::fs::read_to_string(fixture_path()).expect("golden fixture");
        let cases: Vec<serde_json::Value> = serde_json::from_str(&raw).expect("valid json");
        for case in cases {
            let messages: Vec<ChatMessage> =
                serde_json::from_value(case["messages"].clone()).expect("messages");
            let mode = match case["thinking_mode"].as_str().expect("mode") {
                "thinking" => ThinkingMode::Thinking,
                _ => ThinkingMode::Chat,
            };
            let options = ChatTemplateOptions {
                thinking_mode: mode,
                reasoning_effort: case["reasoning_effort"].as_str().map(str::to_owned),
                ..ChatTemplateOptions::default()
            };
            let encoded = tokenizer.encode_chat(&messages, &options).expect("encode");
            let expected: Vec<u32> = case["ids"]
                .as_array()
                .expect("ids")
                .iter()
                .map(|value| value.as_u64().expect("id") as u32)
                .collect();
            assert_eq!(
                encoded.token_ids, expected,
                "case {} token IDs mismatch",
                case["name"]
            );
        }
        assert!(tokenizer.is_eos(1), "EOS token id must be 1");
        let (token_str, token_bytes) = tokenizer.decode_single_token(1);
        assert_eq!(token_bytes, token_str.as_bytes());
    }
}
