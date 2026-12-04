// Copyright (c) 2026 zstep Contributors
// SPDX-License-Identifier: MIT

//! Chat prompt rendering for DeepSeek-V4.1 (`encoding/encoding.py::encode_messages`)
//! and generic ChatML (`Qwen3.5-35B-A3B` / `Qwen2.5`).
//!
//! Tool calling, images, task tokens, and response-format schemas are not implemented
//! in P0 (`static_capability_zstep` reports `tool_calling = Unsupported`) and return
//! [`TokenizerError::Unsupported`] rather than silently degrading.

use serde::{Deserialize, Serialize};

use crate::tools::{
    DSML_FUNCTION_RESULTS_END, DSML_FUNCTION_RESULTS_START, ResolvedToolChoice, ToolChoice,
    ToolDefinition, render_chatml_tool_calls, render_chatml_tools_prompt,
    render_deepseek_tool_calls, render_deepseek_tools_prompt, validate_tools_and_choice,
};
use crate::{
    ASSISTANT_TOKEN, BOS_TOKEN, EOS_TOKEN, LATEST_REMINDER_TOKEN, Result, SYSTEM_TOKEN,
    THINK_END_TOKEN, THINK_START_TOKEN, TokenizerError, USER_TOKEN,
};

/// Prompt template dialect.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatTemplateFormat {
    #[default]
    DeepSeekV41,
    ChatMl,
}

/// Thinking mode (`chat` renders a closed `</think>` on DeepSeek-V4.1, `thinking` opens `<think>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingMode {
    Chat,
    Thinking,
}

/// Content part inside an OpenAI array-valued `content` field.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContentPart {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub text: Option<String>,
}

/// OpenAI message `content` (`string` or `[{type: "text", text: "..."}]`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
    UnsupportedValue(serde_json::Value),
}

impl MessageContent {
    pub fn resolve_text(&self) -> Result<String> {
        match self {
            Self::Text(text) => Ok(text.clone()),
            Self::Parts(parts) => {
                let mut joined = String::new();
                for part in parts {
                    if part.kind != "text" {
                        return Err(TokenizerError::Unsupported(format!(
                            "multimodal content part type `{}` is not supported",
                            part.kind
                        )));
                    }
                    let Some(text) = &part.text else {
                        return Err(TokenizerError::Invalid(
                            "content part of type `text` is missing `text` field".to_owned(),
                        ));
                    };
                    joined.push_str(text);
                }
                Ok(joined)
            }
            Self::UnsupportedValue(_) => Err(TokenizerError::Invalid(
                "message `content` must be a string or an array of text parts".to_owned(),
            )),
        }
    }
}

/// One OpenAI chat message (text-only subset).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<MessageContent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub function_call: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_blocks: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<serde_json::Value>,
    #[serde(default)]
    pub wo_eos: bool,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".to_owned(),
            content: Some(MessageContent::Text(content.into())),
            ..Self::default()
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_owned(),
            content: Some(MessageContent::Text(content.into())),
            ..Self::default()
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".to_owned(),
            content: Some(MessageContent::Text(content.into())),
            ..Self::default()
        }
    }

    fn is_assistant_or_reminder(&self) -> bool {
        matches!(self.role.as_str(), "assistant" | "latest_reminder")
    }

    fn resolved_content(&self) -> Result<String> {
        match &self.content {
            None => Ok(String::new()),
            Some(content) => content.resolve_text(),
        }
    }

    fn validate_supported(&self) -> Result<()> {
        if self.tools.is_some() {
            return Err(TokenizerError::Unsupported(
                "per-message `tools` is not supported; pass top-level `tools` instead".to_owned(),
            ));
        }
        if self.function_call.is_some() {
            return Err(TokenizerError::Unsupported(
                "legacy `function_call` is not supported; use `tool_calls` instead".to_owned(),
            ));
        }
        if self.tool_calls.is_some() && self.role != "assistant" {
            return Err(TokenizerError::Invalid(
                "`tool_calls` is only valid on `assistant` messages".to_owned(),
            ));
        }
        if self.tool_call_id.is_some() && self.role != "tool" {
            return Err(TokenizerError::Invalid(
                "`tool_call_id` is only valid on `tool` messages".to_owned(),
            ));
        }
        if self.response_format.is_some() {
            return Err(TokenizerError::Unsupported(
                "response_format is not supported by zstep online serving (P0)".to_owned(),
            ));
        }
        if self.task.is_some() {
            return Err(TokenizerError::Unsupported(
                "internal task messages are not supported".to_owned(),
            ));
        }
        if self.content_blocks.is_some() || self.audio.is_some() {
            return Err(TokenizerError::Unsupported(
                "multimodal content blocks are not supported".to_owned(),
            ));
        }
        let _ = self.resolved_content()?;
        Ok(())
    }
}

/// Rendering options mirroring `encode_messages(...)` parameters plus dialect selection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatTemplateOptions {
    #[serde(default)]
    pub format: ChatTemplateFormat,
    pub thinking_mode: ThinkingMode,
    /// `"low" | "high" | "max"` or a numeric string in `1..=100`.
    pub reasoning_effort: Option<String>,
    pub drop_thinking: bool,
    pub add_bos: bool,
    /// Optional OpenAI function tool definitions for the request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ToolDefinition>>,
    /// Optional OpenAI `tool_choice` directive.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    /// OpenAI `parallel_tool_calls`. `false` asks for a single tool call.
    #[serde(default = "default_parallel_tool_calls")]
    pub parallel_tool_calls: bool,
}

fn default_parallel_tool_calls() -> bool {
    true
}

impl Default for ChatTemplateOptions {
    fn default() -> Self {
        Self {
            format: ChatTemplateFormat::DeepSeekV41,
            thinking_mode: ThinkingMode::Chat,
            reasoning_effort: None,
            drop_thinking: true,
            add_bos: true,
            tools: None,
            tool_choice: None,
            parallel_tool_calls: true,
        }
    }
}

impl ChatTemplateOptions {
    pub fn chat() -> Self {
        Self::default()
    }

    pub fn for_format(format: ChatTemplateFormat) -> Self {
        Self {
            format,
            ..Self::default()
        }
    }

    pub fn thinking(effort: Option<&str>) -> Self {
        Self {
            thinking_mode: ThinkingMode::Thinking,
            reasoning_effort: effort.map(str::to_owned),
            ..Self::default()
        }
    }
}

fn reasoning_budget(effort: Option<&str>) -> Result<u32> {
    let Some(raw) = effort else {
        return Ok(75); // DEFAULT_REASONING_EFFORT = "high"
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "none" | "off" => Ok(0),
        "minimal" => Ok(25),
        "low" => Ok(50),
        "medium" => Ok(65),
        "high" => Ok(75),
        "xhigh" | "max" => Ok(100),
        other => {
            let budget: u32 = other.parse().map_err(|_| {
                TokenizerError::Invalid(format!(
                    "invalid reasoning_effort `{raw}`: expected none/off/minimal/low/medium/high/xhigh/max or an integer in 1..=100"
                ))
            })?;
            if (1..=100).contains(&budget) {
                Ok(budget)
            } else {
                Err(TokenizerError::Invalid(format!(
                    "reasoning_effort {budget} is outside 1..=100"
                )))
            }
        }
    }
}

fn render_reasoning_effort(
    index: usize,
    mode: ThinkingMode,
    effort: Option<&str>,
) -> Result<String> {
    if index != 0 || mode != ThinkingMode::Thinking {
        return Ok(String::new());
    }
    let budget = reasoning_budget(effort)?;
    Ok(format!(
        "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
    ))
}

fn find_last_user_index(messages: &[ChatMessage]) -> Option<usize> {
    messages
        .iter()
        .enumerate()
        .rev()
        .find(|(index, message)| message.role == "user" || (message.role == "system" && *index > 0))
        .map(|(index, _)| index)
}

/// Drop reasoning content / assistant history before the last user turn
/// (`_drop_thinking_messages` in the reference implementation).
fn drop_thinking_messages(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    let last_user_index = find_last_user_index(messages);
    messages
        .iter()
        .enumerate()
        .filter_map(|(index, message)| {
            let keep_role = matches!(
                message.role.as_str(),
                "user" | "system" | "tool" | "latest_reminder" | "direct_search_results"
            );
            let after_last_user = last_user_index.is_some_and(|last| index >= last);
            if keep_role || after_last_user {
                Some(message.clone())
            } else if message.role == "assistant" {
                let mut clone = message.clone();
                clone.reasoning_content = None;
                Some(clone)
            } else {
                None
            }
        })
        .collect()
}

fn render_deepseek_message(
    index: usize,
    messages: &[ChatMessage],
    options: &ChatTemplateOptions,
    tools_prompt: &str,
) -> Result<String> {
    let message = &messages[index];
    let last_user_index = find_last_user_index(messages);
    let thinking = options.thinking_mode == ThinkingMode::Thinking;
    let effort_prompt = render_reasoning_effort(
        index,
        options.thinking_mode,
        options.reasoning_effort.as_deref(),
    )?;
    let inject_tools = index == 0 && !tools_prompt.is_empty();

    let mut prompt = String::new();
    if index == 0 && (!effort_prompt.is_empty() || inject_tools || message.role == "system") {
        prompt.push_str(SYSTEM_TOKEN);
    }
    prompt.push_str(&effort_prompt);

    let content = message.resolved_content()?;
    match message.role.as_str() {
        "system" => {
            if index > 0 {
                prompt.push_str(SYSTEM_TOKEN);
            }
            prompt.push_str(&content);
            if inject_tools {
                if !content.is_empty() {
                    prompt.push_str("\n\n");
                }
                prompt.push_str(tools_prompt);
            }
        }
        "user" => {
            if inject_tools {
                prompt.push_str(tools_prompt);
            }
            prompt.push_str(USER_TOKEN);
            prompt.push_str(&content);
        }
        "latest_reminder" => {
            if inject_tools {
                prompt.push_str(tools_prompt);
            }
            prompt.push_str(LATEST_REMINDER_TOKEN);
            prompt.push_str(&content);
        }
        "tool" => {
            if inject_tools {
                prompt.push_str(tools_prompt);
            }
            let prev_is_tool = index > 0 && messages[index - 1].role == "tool";
            let next_is_tool = index + 1 < messages.len() && messages[index + 1].role == "tool";
            if !prev_is_tool {
                prompt.push_str(DSML_FUNCTION_RESULTS_START);
                prompt.push('\n');
            }
            prompt.push_str("<result>");
            prompt.push_str(&content);
            prompt.push_str("</result>\n");
            if !next_is_tool {
                prompt.push_str(DSML_FUNCTION_RESULTS_END);
            }
        }
        "assistant" => {
            if inject_tools {
                prompt.push_str(tools_prompt);
            }
            let thinking_part = if thinking && (last_user_index.is_some_and(|last| index > last)) {
                format!(
                    "{}{}",
                    message.reasoning_content.as_deref().unwrap_or(""),
                    THINK_END_TOKEN
                )
            } else {
                String::new()
            };
            prompt.push_str(&thinking_part);
            prompt.push_str(&content);
            if let Some(raw_calls) = &message.tool_calls {
                let dsml = render_deepseek_tool_calls(raw_calls)?;
                if !dsml.is_empty() {
                    if !content.is_empty() {
                        prompt.push('\n');
                    }
                    prompt.push_str(&dsml);
                }
            }
            if !message.wo_eos {
                prompt.push_str(EOS_TOKEN);
            }
        }
        other => {
            return Err(TokenizerError::Invalid(format!("unknown role `{other}`")));
        }
    }

    if index + 1 < messages.len() && !messages[index + 1].is_assistant_or_reminder() {
        return Ok(prompt);
    }

    let is_last_in_tool_run = message.role == "tool"
        && !(index + 1 < messages.len() && messages[index + 1].role == "tool");
    if message.role == "user" || (message.role == "system" && index > 0) || is_last_in_tool_run {
        prompt.push_str(ASSISTANT_TOKEN);
        let last_user = last_user_index.unwrap_or(usize::MAX);
        if thinking && (!options.drop_thinking || index >= last_user) {
            prompt.push_str(THINK_START_TOKEN);
        } else {
            prompt.push_str(THINK_END_TOKEN);
        }
    }
    Ok(prompt)
}

fn render_chatml(
    messages: &[ChatMessage],
    options: &ChatTemplateOptions,
    tools_prompt: &str,
) -> Result<String> {
    if let Some(effort) = options.reasoning_effort.as_deref() {
        let _ = reasoning_budget(Some(effort))?;
    }
    let mut prompt = String::new();
    let has_leading_system = messages.first().is_some_and(|m| m.role == "system");
    if !tools_prompt.is_empty() && !has_leading_system {
        prompt.push_str("<|im_start|>system\n");
        prompt.push_str(tools_prompt);
        prompt.push_str("<|im_end|>\n");
    }

    let mut index = 0usize;
    while index < messages.len() {
        let message = &messages[index];
        let content = message.resolved_content()?;
        match message.role.as_str() {
            "system" => {
                prompt.push_str("<|im_start|>system\n");
                prompt.push_str(&content);
                if index == 0 && !tools_prompt.is_empty() {
                    if !content.is_empty() {
                        prompt.push_str("\n\n");
                    }
                    prompt.push_str(tools_prompt);
                }
                prompt.push_str("<|im_end|>\n");
                index += 1;
            }
            "user" => {
                prompt.push_str("<|im_start|>user\n");
                prompt.push_str(&content);
                prompt.push_str("<|im_end|>\n");
                index += 1;
            }
            "assistant" => {
                prompt.push_str("<|im_start|>assistant\n");
                if let Some(reasoning) = message.reasoning_content.as_deref()
                    && !reasoning.is_empty()
                {
                    prompt.push_str("<think>\n");
                    prompt.push_str(reasoning);
                    prompt.push_str("\n</think>\n\n");
                }
                prompt.push_str(&content);
                if let Some(raw_calls) = &message.tool_calls {
                    let rendered_calls = render_chatml_tool_calls(raw_calls)?;
                    if !rendered_calls.is_empty() {
                        if !content.is_empty() {
                            prompt.push('\n');
                        }
                        prompt.push_str(&rendered_calls);
                    }
                }
                let is_last = index + 1 == messages.len();
                if !(is_last && message.wo_eos) {
                    prompt.push_str("<|im_end|>\n");
                }
                index += 1;
            }
            "tool" => {
                prompt.push_str("<|im_start|>user\n");
                let mut first = true;
                while index < messages.len() && messages[index].role == "tool" {
                    let tool_content = messages[index].resolved_content()?;
                    if !first {
                        prompt.push('\n');
                    }
                    first = false;
                    prompt.push_str("<tool_response>\n");
                    prompt.push_str(&tool_content);
                    prompt.push_str("\n</tool_response>");
                    index += 1;
                }
                prompt.push_str("<|im_end|>\n");
            }
            other => {
                return Err(TokenizerError::Invalid(format!("unknown role `{other}`")));
            }
        }
    }
    let needs_generation_prompt = messages
        .last()
        .is_some_and(|last| !(last.role == "assistant" && last.wo_eos));
    if needs_generation_prompt {
        prompt.push_str("<|im_start|>assistant\n");
        if options.thinking_mode == ThinkingMode::Thinking {
            prompt.push_str("<think>\n");
        }
    }
    Ok(prompt)
}

fn note_single_tool(prompt: &mut String, parallel: bool) {
    if !parallel && !prompt.is_empty() {
        prompt.push_str("\nInvoke at most one tool.");
    }
}

fn strip_leading_think(text: &mut String) {
    let Some(rest) = text.strip_prefix(THINK_START_TOKEN) else {
        return;
    };
    let rest = rest.strip_prefix('\n').unwrap_or(rest);
    *text = rest.to_owned();
}

/// Split a thinking-mode completion on `</think>`.
///
/// The opening `<think>` is part of the prompt, so the generation is
/// `{reasoning}</think>{answer}`. Chat mode returns the text unchanged.
/// A thinking-mode generation truncated before `</think>` (e.g. `max_tokens` hit)
/// keeps the partial chain-of-thought in `reasoning_content` with empty `content`.
pub fn split_reasoning_content(text: &str, thinking: bool) -> (Option<String>, String) {
    if !thinking {
        return (None, text.to_owned());
    }
    let Some(end) = text.find(THINK_END_TOKEN) else {
        let mut reasoning = text.to_owned();
        strip_leading_think(&mut reasoning);
        let reasoning = reasoning.trim().to_owned();
        return if reasoning.is_empty() {
            (None, String::new())
        } else {
            (Some(reasoning), String::new())
        };
    };
    let mut reasoning = text[..end].to_owned();
    strip_leading_think(&mut reasoning);
    let reasoning = reasoning.trim().to_owned();
    let mut content = text[end + THINK_END_TOKEN.len()..].to_owned();
    if let Some(stripped) = content.strip_prefix('\n') {
        content = stripped.to_owned();
    }
    (Some(reasoning), content)
}

/// One piece of a thinking-mode stream.
///
/// Reasoning text is streamed incrementally as soon as bytes cannot be part of a
/// split `</think>` closing tag (at most 7 bytes held back at the tail).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReasoningPiece {
    Reasoning(String),
    Content(String),
}

/// Longest trailing suffix length of `text` that is a non-empty prefix of `needle`.
fn pending_tag_suffix_len(text: &str, needle: &str) -> usize {
    let max_len = text.len().min(needle.len().saturating_sub(1));
    for len in (1..=max_len).rev() {
        let start = text.len() - len;
        if text.is_char_boundary(start) && needle.starts_with(&text[start..]) {
            return len;
        }
    }
    0
}

#[derive(Debug)]
pub struct ReasoningSplitter {
    enabled: bool,
    pending: String,
    closed: bool,
    emitted_reasoning: bool,
    strip_leading_content_nl: bool,
}

impl ReasoningSplitter {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            pending: String::new(),
            closed: !enabled,
            emitted_reasoning: false,
            strip_leading_content_nl: false,
        }
    }

    /// Returns `true` while the splitter is still inside the thinking segment (before `</think>`).
    pub fn is_in_reasoning(&self) -> bool {
        self.enabled && !self.closed
    }

    pub fn push(&mut self, chunk: &str) -> Vec<ReasoningPiece> {
        if chunk.is_empty() {
            return Vec::new();
        }
        if !self.enabled {
            return vec![ReasoningPiece::Content(chunk.to_owned())];
        }
        if self.closed {
            let mut text = chunk.to_owned();
            if self.strip_leading_content_nl {
                self.strip_leading_content_nl = false;
                if let Some(stripped) = text.strip_prefix('\n') {
                    text = stripped.to_owned();
                }
            }
            return if text.is_empty() {
                Vec::new()
            } else {
                vec![ReasoningPiece::Content(text)]
            };
        }

        self.pending.push_str(chunk);

        // Strip optional echoed leading `<think>` (and one following `\n`) before emitting reasoning.
        if !self.emitted_reasoning {
            if let Some(rest) = self.pending.strip_prefix(THINK_START_TOKEN) {
                let mut trimmed = rest.to_owned();
                if let Some(after_nl) = trimmed.strip_prefix('\n') {
                    trimmed = after_nl.to_owned();
                } else if trimmed.is_empty() {
                    self.pending.clear();
                    self.emitted_reasoning = true;
                    return Vec::new();
                }
                self.pending = trimmed;
                self.emitted_reasoning = true;
            } else if THINK_START_TOKEN.starts_with(&self.pending) {
                return Vec::new();
            }
        }

        if let Some(end) = self.pending.find(THINK_END_TOKEN) {
            let reasoning = self.pending[..end].to_owned();
            let mut content = self.pending[end + THINK_END_TOKEN.len()..].to_owned();
            self.pending.clear();
            self.closed = true;
            let mut out = Vec::new();
            if !reasoning.is_empty() {
                self.emitted_reasoning = true;
                out.push(ReasoningPiece::Reasoning(reasoning));
            }
            if content.is_empty() {
                self.strip_leading_content_nl = true;
            } else {
                if let Some(stripped) = content.strip_prefix('\n') {
                    content = stripped.to_owned();
                }
                if !content.is_empty() {
                    out.push(ReasoningPiece::Content(content));
                }
            }
            return out;
        }

        // Stream all reasoning text except a possible partial `</think>` prefix at the tail.
        let keep = pending_tag_suffix_len(&self.pending, THINK_END_TOKEN);
        let emit_end = self.pending.len() - keep;
        if emit_end == 0 {
            return Vec::new();
        }
        let emit = self.pending[..emit_end].to_owned();
        self.pending.drain(..emit_end);
        self.emitted_reasoning = true;
        vec![ReasoningPiece::Reasoning(emit)]
    }

    /// Flush remaining buffered text on stream completion.
    ///
    /// If thinking mode was active and `</think>` was never emitted (e.g. `max_tokens` hit),
    /// the remaining buffered tail stays in `Reasoning` rather than leaking into `Content`.
    pub fn finish(&mut self) -> Vec<ReasoningPiece> {
        if self.pending.is_empty() {
            self.closed = true;
            return Vec::new();
        }
        let mut rest = std::mem::take(&mut self.pending);
        if self.enabled && !self.closed {
            self.closed = true;
            if !self.emitted_reasoning {
                strip_leading_think(&mut rest);
            }
            if rest.is_empty() {
                Vec::new()
            } else {
                vec![ReasoningPiece::Reasoning(rest)]
            }
        } else {
            self.closed = true;
            vec![ReasoningPiece::Content(rest)]
        }
    }
}

/// Render a prompt string from OpenAI-style messages according to `options.format`.
pub fn render_chat(messages: &[ChatMessage], options: &ChatTemplateOptions) -> Result<String> {
    if messages.is_empty() {
        return Err(TokenizerError::Invalid(
            "messages must contain at least one entry".to_owned(),
        ));
    }
    for message in messages {
        message.validate_supported()?;
    }
    let resolved_choice =
        validate_tools_and_choice(options.tools.as_deref(), options.tool_choice.as_ref())?;
    let tools_slice = options.tools.as_deref().unwrap_or(&[]);

    if options.format == ChatTemplateFormat::ChatMl {
        let mut tools_prompt = if matches!(resolved_choice, ResolvedToolChoice::None) {
            String::new()
        } else {
            render_chatml_tools_prompt(tools_slice, &resolved_choice)
        };
        note_single_tool(&mut tools_prompt, options.parallel_tool_calls);
        return render_chatml(messages, options, &tools_prompt);
    }

    let mut tools_prompt = if matches!(resolved_choice, ResolvedToolChoice::None) {
        String::new()
    } else {
        render_deepseek_tools_prompt(tools_slice, &resolved_choice)
    };
    note_single_tool(&mut tools_prompt, options.parallel_tool_calls);

    let effective = if options.thinking_mode == ThinkingMode::Thinking && options.drop_thinking {
        drop_thinking_messages(messages)
    } else {
        messages.to_vec()
    };
    if effective.is_empty() {
        return Err(TokenizerError::Invalid(
            "no messages left to render after dropping thinking history".to_owned(),
        ));
    }

    let mut prompt = String::new();
    if options.add_bos {
        prompt.push_str(BOS_TOKEN);
    }
    for index in 0..effective.len() {
        prompt.push_str(&render_deepseek_message(
            index,
            &effective,
            options,
            &tools_prompt,
        )?);
    }
    Ok(prompt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thinking_completion_splits_on_close_tag() {
        let (reasoning, content) = split_reasoning_content("step one\n</think>\nfour", true);
        assert_eq!(reasoning.as_deref(), Some("step one"));
        assert_eq!(content, "four");
        let (reasoning, content) = split_reasoning_content("<think>\nstep\n</think>\nok", true);
        assert_eq!(reasoning.as_deref(), Some("step"));
        assert_eq!(content, "ok");
        let (reasoning, content) = split_reasoning_content("plain", true);
        assert_eq!(reasoning.as_deref(), Some("plain"));
        assert_eq!(content, "");
        let (reasoning, content) = split_reasoning_content("x</think>y", false);
        assert!(reasoning.is_none());
        assert_eq!(content, "x</think>y");
    }

    #[test]
    fn streaming_reasoning_splitter_streams_incrementally_and_handles_split_close_tag() {
        let mut splitter = ReasoningSplitter::new(true);
        assert!(splitter.is_in_reasoning());

        // Streams reasoning immediately without waiting for `</think>`
        assert_eq!(
            splitter.push("step one "),
            vec![ReasoningPiece::Reasoning("step one ".to_owned())]
        );
        assert!(splitter.is_in_reasoning());

        // Partial `</th` is held back while non-tag prefix streams immediately
        assert_eq!(
            splitter.push("done</th"),
            vec![ReasoningPiece::Reasoning("done".to_owned())]
        );
        assert!(splitter.is_in_reasoning());

        // Completing `ink>\nanswer` closes reasoning and emits visible content
        assert_eq!(
            splitter.push("ink>\nanswer"),
            vec![ReasoningPiece::Content("answer".to_owned())]
        );
        assert!(!splitter.is_in_reasoning());
        assert_eq!(
            splitter.push(" more"),
            vec![ReasoningPiece::Content(" more".to_owned())]
        );
        assert!(splitter.finish().is_empty());

        // Truncated thinking without `</think>` stays in Reasoning on finish()
        let mut truncated = ReasoningSplitter::new(true);
        assert_eq!(
            truncated.push("partial</thi"),
            vec![ReasoningPiece::Reasoning("partial".to_owned())]
        );
        assert_eq!(
            truncated.finish(),
            vec![ReasoningPiece::Reasoning("</thi".to_owned())]
        );
    }

    #[test]
    fn parallel_false_adds_single_tool_instruction() {
        let tools = vec![crate::tools::ToolDefinition {
            kind: "function".to_owned(),
            function: crate::tools::FunctionDefinition {
                name: "get_weather".to_owned(),
                description: None,
                parameters: None,
                strict: None,
            },
        }];
        let mut options = ChatTemplateOptions::chat();
        options.tools = Some(tools);
        options.parallel_tool_calls = false;
        let prompt = render_chat(&[ChatMessage::user("hi")], &options).expect("render");
        assert!(prompt.contains("Invoke at most one tool."));
    }

    #[test]
    fn chat_mode_appends_closed_thinking_tag() {
        let messages = vec![ChatMessage::user("hi")];
        let prompt = render_chat(&messages, &ChatTemplateOptions::chat()).expect("render");
        assert_eq!(
            prompt,
            "<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜></think>"
        );
    }

    #[test]
    fn thinking_mode_appends_reasoning_effort_and_open_tag() {
        let messages = vec![ChatMessage::user("1+1=?")];
        let prompt =
            render_chat(&messages, &ChatTemplateOptions::thinking(Some("low"))).expect("render");
        assert!(prompt.starts_with("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 50 "));
        assert!(prompt.ends_with("<｜Assistant｜><think>"));
    }

    #[test]
    fn mid_conversation_system_gets_own_frame() {
        let messages = vec![
            ChatMessage::user("a"),
            ChatMessage::assistant("b"),
            ChatMessage::system("late"),
            ChatMessage::user("c"),
        ];
        let prompt = render_chat(&messages, &ChatTemplateOptions::chat()).expect("render");
        assert!(prompt.contains("<｜end▁of▁sentence｜><｜System｜>late<｜User｜>c"));
    }

    #[test]
    fn tools_and_multimodal_content_parts_are_rejected_while_text_parts_work() {
        let mut message = ChatMessage::user("hi");
        message.tools = Some(serde_json::json!([]));
        assert!(matches!(
            render_chat(&[message], &ChatTemplateOptions::chat()),
            Err(TokenizerError::Unsupported(_))
        ));

        let img_msg: ChatMessage = serde_json::from_value(serde_json::json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "describe this"},
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
            ]
        }))
        .expect("deserialize multimodal array");
        assert!(matches!(
            render_chat(&[img_msg], &ChatTemplateOptions::chat()),
            Err(TokenizerError::Unsupported(_))
        ));

        let text_parts_msg: ChatMessage = serde_json::from_value(serde_json::json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "Hello "},
                {"type": "text", "text": "world"}
            ]
        }))
        .expect("deserialize text parts");
        let rendered =
            render_chat(&[text_parts_msg], &ChatTemplateOptions::chat()).expect("render text");
        assert!(rendered.contains("Hello world"));
    }

    #[test]
    fn reasoning_effort_supports_standard_levels_and_rejects_invalid() {
        let messages = vec![ChatMessage::user("hi")];
        let med =
            render_chat(&messages, &ChatTemplateOptions::thinking(Some("medium"))).expect("medium");
        assert!(med.contains("Reasoning Effort: 65 "));
        let min = render_chat(&messages, &ChatTemplateOptions::thinking(Some("minimal")))
            .expect("minimal");
        assert!(min.contains("Reasoning Effort: 25 "));
        let xhigh =
            render_chat(&messages, &ChatTemplateOptions::thinking(Some("xhigh"))).expect("xhigh");
        assert!(xhigh.contains("Reasoning Effort: 100 "));
        let off = render_chat(&messages, &ChatTemplateOptions::thinking(Some("off"))).expect("off");
        assert!(off.contains("Reasoning Effort: 0 "));
        assert!(matches!(
            render_chat(&messages, &ChatTemplateOptions::thinking(Some("extreme"))),
            Err(TokenizerError::Invalid(_))
        ));
        assert!(matches!(
            render_chat(&messages, &ChatTemplateOptions::thinking(Some("101"))),
            Err(TokenizerError::Invalid(_))
        ));
    }

    #[test]
    fn drop_thinking_follows_reference_semantics() {
        let mut history = ChatMessage::assistant("history-answer");
        history.reasoning_content = Some("history-thoughts".to_owned());
        let with_history = vec![ChatMessage::user("u1"), history, ChatMessage::user("u2")];
        let dropped =
            render_chat(&with_history, &ChatTemplateOptions::thinking(None)).expect("render");
        assert!(
            !dropped.contains("history-thoughts"),
            "history reasoning must be dropped"
        );
        assert!(dropped.ends_with("<｜Assistant｜><think>"));

        let mut current = ChatMessage::assistant("answer");
        current.reasoning_content = Some("current-thoughts".to_owned());
        let with_current = vec![ChatMessage::user("u1"), current];
        let mut options = ChatTemplateOptions::thinking(None);
        options.drop_thinking = false;
        let kept = render_chat(&with_current, &options).expect("render");
        assert!(
            kept.contains("current-thoughts</think>"),
            "current-turn reasoning must render"
        );
    }

    #[test]
    fn deepseek_tools_and_multiturn_tool_results_render_dsml() {
        let tool: crate::ToolDefinition = serde_json::from_value(serde_json::json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get city weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
        }))
        .expect("tool");

        let mut assistant_call = ChatMessage::assistant("");
        assistant_call.tool_calls = Some(serde_json::json!([{
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\",\"days\":2}"}
        }]));
        let mut tool_result = ChatMessage {
            role: "tool".to_owned(),
            content: Some(MessageContent::Text("{\"temp\":20}".to_owned())),
            tool_call_id: Some("call_1".to_owned()),
            ..ChatMessage::default()
        };
        let messages = vec![
            ChatMessage::user("weather in Paris?"),
            assistant_call,
            tool_result.clone(),
        ];
        let mut opts = ChatTemplateOptions::chat();
        opts.tools = Some(vec![tool.clone()]);
        let prompt = render_chat(&messages, &opts).expect("render dsml tools");
        assert!(prompt.contains("<｜System｜>## Tools"));
        assert!(prompt.contains("get_weather"));
        assert!(prompt.contains("<｜DSML｜ calls>"));
        assert!(prompt.contains("<｜DSML｜ invoke name=\"get_weather\">"));
        assert!(prompt.contains("string=\"true\">Paris</｜DSML｜ parameter>"));
        assert!(prompt.contains("string=\"false\">2</｜DSML｜ parameter>"));
        assert!(
            prompt.contains(
                "<function_results>\n<result>{\"temp\":20}</result>\n</function_results>"
            )
        );
        assert!(prompt.ends_with("<｜Assistant｜></think>"));

        // ChatML rendering with tools + tool response
        let mut chatml_opts = ChatTemplateOptions::for_format(ChatTemplateFormat::ChatMl);
        chatml_opts.tools = Some(vec![tool]);
        tool_result.content = Some(MessageContent::Text("{\"temp\":20}".to_owned()));
        let chatml = render_chat(&messages, &chatml_opts).expect("render chatml tools");
        assert!(chatml.contains("<|im_start|>system\n# Tools"));
        assert!(chatml.contains("<tools>\n"));
        assert!(chatml.contains("<tool_call>\n"));
        assert!(chatml.contains(
            "<|im_start|>user\n<tool_response>\n{\"temp\":20}\n</tool_response><|im_end|>\n"
        ));
        assert!(chatml.ends_with("<|im_start|>assistant\n"));
    }
}
