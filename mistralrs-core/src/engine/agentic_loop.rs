use std::{path::Path, sync::Arc};

use either::Either;
use image::DynamicImage;
use indexmap::IndexMap;
use num_traits::ToPrimitive;

use serde_json::Value;

use crate::{
    files::{
        compose_tool_response_with_files, file_to_tool_input_file, input_files_message,
        merge_required_outputs_into_args, required_files_tool_addendum, tool_file_to_file, File,
        RequestedFile,
    },
    get_mut_arcmutex,
    pipeline::SupportedModality,
    response::{AgenticToolCallData, AgenticToolCallPhase},
    search,
    tools::ToolCallbacksWithTools,
    AgentPermission, AgentToolApproval, AgentToolApprovalCallback, AgentToolApprovalDecision,
    AgentToolApprovalHandler, AgentToolKind, AgentToolMetadata, AgentToolSource,
    ChatCompletionChunkResponse, MessageContent, NormalRequest, RequestMessage, Response,
    ToolCallResponse, ToolChoice, Usage, WebSearchOptions,
};

use super::file_tools::{do_list_files, do_read_file};
use super::Engine;

/// Default cap on tool-use rounds when the request doesn't set one.
pub const DEFAULT_MAX_TOOL_ROUNDS: usize = 256;

/// Set on inner probe requests so `handle_request` doesn't re-enter the loop. Distinct from `None` (unset).
pub const AGENTIC_LOOP_REENTRY_SENTINEL: Option<usize> = Some(0);
const MAX_SKILL_TREE_ENTRIES: usize = 80;
const MAX_SKILL_TREE_DEPTH: usize = 4;

/// Turn = number of completed user messages.
fn count_user_messages(request: &NormalRequest) -> usize {
    get_messages(request)
        .iter()
        .filter(|m| {
            matches!(
                m.get("role"),
                Some(Either::Left(s)) if s == "user"
            )
        })
        .count()
        .saturating_sub(1)
}

fn get_messages(request: &NormalRequest) -> &Vec<IndexMap<String, MessageContent>> {
    match &request.messages {
        RequestMessage::Chat { messages, .. } | RequestMessage::MultimodalChat { messages, .. } => {
            messages
        }
        _ => unreachable!(),
    }
}

pub(super) fn get_messages_mut(
    request: &mut NormalRequest,
) -> &mut Vec<IndexMap<String, MessageContent>> {
    match &mut request.messages {
        RequestMessage::Chat { messages, .. } | RequestMessage::MultimodalChat { messages, .. } => {
            messages
        }
        _ => unreachable!(),
    }
}

fn shell_skill_dir_name(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn append_skill_tree(content: &mut String, source_path: &Path, mounted_dir: &str) {
    content.push_str("  File tree:\n");
    let mut entries = 0;
    append_skill_tree_entries(content, source_path, mounted_dir, 2, &mut entries);
    if entries >= MAX_SKILL_TREE_ENTRIES {
        content.push_str("    ...\n");
    }
}

fn append_skill_tree_entries(
    content: &mut String,
    source_path: &Path,
    mounted_path: &str,
    depth: usize,
    entries: &mut usize,
) {
    if depth > MAX_SKILL_TREE_DEPTH || *entries >= MAX_SKILL_TREE_ENTRIES {
        return;
    }

    let Ok(read_dir) = std::fs::read_dir(source_path) else {
        content.push_str(&format!("    - {mounted_path}/ (unavailable)\n"));
        *entries += 1;
        return;
    };
    let mut children = read_dir.filter_map(Result::ok).collect::<Vec<_>>();
    children.sort_by_key(|entry| entry.file_name());

    for child in children {
        if *entries >= MAX_SKILL_TREE_ENTRIES {
            return;
        }
        let file_name = child.file_name().to_string_lossy().to_string();
        let child_mounted_path = format!("{mounted_path}/{file_name}");
        let Ok(file_type) = child.file_type() else {
            continue;
        };
        let indent = "  ".repeat(depth);
        if file_type.is_dir() {
            content.push_str(&format!("{indent}- {child_mounted_path}/\n"));
            *entries += 1;
            append_skill_tree_entries(
                content,
                &child.path(),
                &child_mounted_path,
                depth + 1,
                entries,
            );
        } else if file_type.is_file() {
            content.push_str(&format!("{indent}- {child_mounted_path}\n"));
            *entries += 1;
        }
    }
}

fn inject_shell_skills_message(request: &mut NormalRequest) {
    let Some(shell_options) = &request.shell_options else {
        return;
    };
    if shell_options.skills.is_empty() {
        return;
    }

    let mut content = String::from(
        "Uploaded skills are folders available to the shell tool in the session working directory.\n\
         Skills are not shell commands and are not installed on PATH. Do not invent commands named \
         after a skill.\n\
         Before running any command from a skill, you must read that skill's SKILL.md file. This is \
         required.\n\
         After reading SKILL.md, follow its workflow. If the skill uses bundled scripts, run them by \
         path under the skill folder, for example `python skills/<skill-name>/scripts/<script>.py ...`.\n",
    );
    for skill in &shell_options.skills {
        let mounted_dir = format!("skills/{}", shell_skill_dir_name(&skill.name));
        content.push_str(&format!("- {}: {}\n", skill.name, skill.description));
        content.push_str(&format!(
            "  Required first command: `cat {mounted_dir}/SKILL.md`\n"
        ));
        append_skill_tree(&mut content, &skill.source_path, &mounted_dir);
    }

    let messages = get_messages_mut(request);
    let mut message: IndexMap<String, MessageContent> = IndexMap::new();
    message.insert("role".to_string(), Either::Left("system".to_string()));
    message.insert("content".to_string(), Either::Left(content));
    messages.insert(0, message);
}

pub(super) fn inject_input_files_message(request: &mut NormalRequest) {
    let Some(content) = input_files_message(&request.input_files) else {
        return;
    };
    let messages = get_messages_mut(request);
    let mut message: IndexMap<String, MessageContent> = IndexMap::new();
    message.insert("role".to_string(), Either::Left("system".to_string()));
    message.insert("content".to_string(), Either::Left(content));
    messages.insert(0, message);
}

/// Count of prepended system messages, kept out of the saved session so the next turn's splice still matches.
fn inject_context_messages(request: &mut NormalRequest) -> usize {
    let client_messages = get_messages(request).len();
    inject_shell_skills_message(request);
    inject_input_files_message(request);
    get_messages(request).len() - client_messages
}

/// Structured `tool_calls` field for the assistant message. Required by templates (Gemma 4 etc.) that render from `message.tool_calls`.
fn build_tool_calls_field(tc: &ToolCallResponse) -> MessageContent {
    let mut tc_map = IndexMap::new();
    tc_map.insert("id".to_string(), Value::String(tc.id.clone()));
    tc_map.insert("type".to_string(), Value::String("function".to_string()));
    let mut function_map = serde_json::Map::new();
    function_map.insert("name".to_string(), Value::String(tc.function.name.clone()));
    let args_value = serde_json::from_str(&tc.function.arguments)
        .unwrap_or(Value::String(tc.function.arguments.clone()));
    function_map.insert("arguments".to_string(), args_value);
    tc_map.insert("function".to_string(), Value::Object(function_map));
    Either::Right(vec![tc_map])
}

pub(super) fn append_assistant_tool_call(
    messages: &mut Vec<IndexMap<String, MessageContent>>,
    tc: &ToolCallResponse,
) {
    let mut message: IndexMap<String, MessageContent> = IndexMap::new();
    message.insert("role".to_string(), Either::Left("assistant".to_string()));
    message.insert("content".to_string(), Either::Left(String::new()));
    message.insert("tool_calls".to_string(), build_tool_calls_field(tc));
    messages.push(message);
}

fn attach_reasoning_to_latest_assistant_tool_call(
    messages: &mut [IndexMap<String, MessageContent>],
    reasoning_content: Option<&str>,
) {
    let Some(reasoning_content) = reasoning_content.filter(|content| !content.is_empty()) else {
        return;
    };
    let Some(message) = messages.iter_mut().rev().find(|message| {
        message.contains_key("tool_calls")
            && matches!(message.get("role"), Some(Either::Left(role)) if role == "assistant")
    }) else {
        return;
    };
    message.insert(
        "reasoning_content".to_string(),
        Either::Left(reasoning_content.to_string()),
    );
}

pub(super) fn append_tool_response(
    messages: &mut Vec<IndexMap<String, MessageContent>>,
    tool_name: &str,
    content: String,
) {
    let mut message: IndexMap<String, MessageContent> = IndexMap::new();
    message.insert("role".to_string(), Either::Left("tool".to_string()));
    message.insert("name".to_string(), Either::Left(tool_name.to_string()));
    message.insert("content".to_string(), Either::Left(content));
    messages.push(message);
}

/// Upgrade `Chat` to `MultimodalChat` in place. No-op if already multimodal.
pub(super) fn upgrade_to_multimodal(request: &mut NormalRequest) {
    let dummy = RequestMessage::Chat {
        messages: vec![],
        enable_thinking: None,
        reasoning_effort: None,
    };
    let old = std::mem::replace(&mut request.messages, dummy);
    request.messages = match old {
        RequestMessage::Chat {
            messages,
            enable_thinking,
            reasoning_effort,
        } => RequestMessage::MultimodalChat {
            images: Vec::new(),
            audios: Vec::new(),
            videos: Vec::new(),
            messages,
            enable_thinking,
            reasoning_effort,
        },
        other @ RequestMessage::MultimodalChat { .. } => other,
        _ => unreachable!(),
    };
}

pub(super) fn get_images_mut(request: &mut NormalRequest) -> &mut Vec<DynamicImage> {
    match &mut request.messages {
        RequestMessage::MultimodalChat { images, .. } => images,
        _ => unreachable!("must call upgrade_to_multimodal first"),
    }
}

pub(super) fn get_videos_mut(request: &mut NormalRequest) -> &mut Vec<crate::VideoInput> {
    match &mut request.messages {
        RequestMessage::MultimodalChat { videos, .. } => videos,
        _ => unreachable!("must call upgrade_to_multimodal first"),
    }
}

/// Append a tool response, routing images/video to the request's multimodal vecs when supported. Otherwise text-only with an error note.
fn append_multimodal_tool_response(
    request: &mut NormalRequest,
    tool_name: &str,
    mut content: String,
    images: Vec<DynamicImage>,
    video_frames: Vec<DynamicImage>,
    supports_vision: bool,
    supports_video: bool,
) {
    let inject_images = !images.is_empty() && supports_vision;
    let inject_video = !video_frames.is_empty() && supports_video;

    if !images.is_empty() && !supports_vision {
        content.push_str(&format!(
            "\n[ERROR: {} image(s) were generated but this model does not support vision input. Do not attempt to generate images.]",
            images.len()
        ));
    }
    if !video_frames.is_empty() && !supports_video {
        content.push_str(&format!(
            "\n[ERROR: {} video frame(s) were generated but this model does not support video input. Do not attempt to generate video.]",
            video_frames.len()
        ));
    }

    if !inject_images && !inject_video {
        let messages = get_messages_mut(request);
        append_tool_response(messages, tool_name, content);
        return;
    }

    upgrade_to_multimodal(request);

    let mut parts: Vec<IndexMap<String, Value>> = Vec::new();

    if inject_images {
        let req_images = get_images_mut(request);
        for img in &images {
            req_images.push(img.clone());
            let mut part = IndexMap::new();
            part.insert("type".to_string(), Value::String("image".to_string()));
            parts.push(part);
        }
    }

    if inject_video {
        let video = crate::VideoInput::from_frames(video_frames, 1.0, None);
        get_videos_mut(request).push(video);
        let mut part = IndexMap::new();
        part.insert("type".to_string(), Value::String("video".to_string()));
        parts.push(part);
    }

    let mut text_part = IndexMap::new();
    text_part.insert("type".to_string(), Value::String("text".to_string()));
    text_part.insert("text".to_string(), Value::String(content));
    parts.push(text_part);

    let messages = get_messages_mut(request);
    let mut message: IndexMap<String, MessageContent> = IndexMap::new();
    message.insert("role".to_string(), Either::Left("tool".to_string()));
    message.insert("name".to_string(), Either::Left(tool_name.to_string()));
    message.insert("content".to_string(), Either::Right(parts));
    messages.push(message);
}

/// `Some(resp)` for `Done`/`Chunk` (caller handles); forwards everything else and returns `None`.
async fn forward_passthrough(
    resp: Response,
    user_sender: &tokio::sync::mpsc::Sender<Response>,
) -> Option<Response> {
    match resp {
        Response::Done(_) | Response::Chunk(_) => Some(resp),
        other => {
            let _ = user_sender.send(other).await;
            None
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct ClientDisconnected;

async fn recv_or_client_disconnect<T>(
    receiver: &mut tokio::sync::mpsc::Receiver<T>,
    user_sender: &tokio::sync::mpsc::Sender<Response>,
) -> Result<Option<T>, ClientDisconnected> {
    tokio::select! {
        biased;
        _ = user_sender.closed() => Err(ClientDisconnected),
        response = receiver.recv() => Ok(response),
    }
}

#[derive(Default)]
struct AgenticUsageAccumulator {
    prompt_tokens: usize,
    completion_tokens: usize,
    reasoning_tokens: Option<usize>,
    total_prompt_time_sec: f32,
    total_completion_time_sec: f32,
    saw_usage: bool,
}

impl AgenticUsageAccumulator {
    fn remaining_reasoning_tokens(&self, limit: Option<usize>) -> Option<usize> {
        limit.map(|limit| limit.saturating_sub(self.reasoning_tokens.unwrap_or_default()))
    }

    fn add(&mut self, usage: &Usage) {
        self.prompt_tokens = self.prompt_tokens.saturating_add(usage.prompt_tokens);
        self.completion_tokens = self
            .completion_tokens
            .saturating_add(usage.completion_tokens);
        if let Some(details) = &usage.completion_tokens_details {
            let reasoning_tokens = self.reasoning_tokens.get_or_insert(0);
            *reasoning_tokens = reasoning_tokens.saturating_add(details.reasoning_tokens);
        }
        self.total_prompt_time_sec += usage.total_prompt_time_sec;
        self.total_completion_time_sec += usage.total_completion_time_sec;
        self.saw_usage = true;
    }

    fn aggregate(&self) -> Option<Usage> {
        self.saw_usage.then(|| {
            let total_tokens = self.prompt_tokens.saturating_add(self.completion_tokens);
            let total_time_sec = self.total_prompt_time_sec + self.total_completion_time_sec;
            Usage {
                completion_tokens: self.completion_tokens,
                prompt_tokens: self.prompt_tokens,
                total_tokens,
                prompt_tokens_details: None,
                completion_tokens_details: self
                    .reasoning_tokens
                    .map(|reasoning_tokens| crate::CompletionTokensDetails { reasoning_tokens }),
                avg_tok_per_sec: tps(total_tokens, total_time_sec),
                avg_prompt_tok_per_sec: tps(self.prompt_tokens, self.total_prompt_time_sec),
                avg_compl_tok_per_sec: tps(self.completion_tokens, self.total_completion_time_sec),
                total_time_sec,
                total_prompt_time_sec: self.total_prompt_time_sec,
                total_completion_time_sec: self.total_completion_time_sec,
            }
        })
    }
}

fn tps(tokens: usize, seconds: f32) -> f32 {
    if seconds > 0.0 {
        tokens.to_f32().unwrap_or(f32::MAX) / seconds
    } else {
        0.0
    }
}

fn session_entry(
    visible_req: &NormalRequest,
    injected_messages: usize,
) -> super::agentic_session::AgenticSessionEntry {
    let messages = get_messages(visible_req)[injected_messages..].to_vec();
    let (images, videos) = match &visible_req.messages {
        RequestMessage::MultimodalChat { images, videos, .. } => (images.clone(), videos.clone()),
        _ => (Vec::new(), Vec::new()),
    };
    super::agentic_session::AgenticSessionEntry::new(messages, images, videos)
}

/// Refreshes file TTLs.
fn save_session(
    engine: &Arc<Engine>,
    session_id: &str,
    visible_req: &NormalRequest,
    injected_messages: usize,
) {
    let entry = session_entry(visible_req, injected_messages);
    engine
        .session_store
        .lock()
        .unwrap()
        .save(session_id.to_string(), entry);
    engine.file_store.touch_session(session_id);
}

use super::tool_dispatch;

#[cfg(feature = "code-execution")]
fn is_code_exec_tool(name: &str) -> bool {
    mistralrs_code_exec::code_exec_tool_called(name)
}
#[cfg(not(feature = "code-execution"))]
fn is_code_exec_tool(_name: &str) -> bool {
    false
}

#[cfg(feature = "code-execution")]
fn is_read_file_tool(name: &str) -> bool {
    name == mistralrs_code_exec::READ_FILE_TOOL_NAME
}
#[cfg(not(feature = "code-execution"))]
fn is_read_file_tool(_name: &str) -> bool {
    false
}

#[cfg(feature = "code-execution")]
fn is_list_files_tool(name: &str) -> bool {
    name == mistralrs_code_exec::LIST_FILES_TOOL_NAME
}
#[cfg(not(feature = "code-execution"))]
fn is_list_files_tool(_name: &str) -> bool {
    false
}

#[cfg(feature = "code-execution")]
fn is_surface_outputs_tool(name: &str) -> bool {
    mistralrs_code_exec::surface_outputs_tool_called(name)
}
#[cfg(not(feature = "code-execution"))]
fn is_surface_outputs_tool(_name: &str) -> bool {
    false
}

#[cfg(feature = "code-execution")]
fn is_shell_tool(name: &str) -> bool {
    mistralrs_code_exec::shell_tool_called(name)
}
#[cfg(not(feature = "code-execution"))]
fn is_shell_tool(_name: &str) -> bool {
    false
}

fn shell_commands_from_args(arguments: &str) -> Vec<String> {
    serde_json::from_str::<serde_json::Value>(arguments)
        .ok()
        .and_then(|v| {
            v.get("commands").and_then(|commands| {
                commands.as_array().map(|commands| {
                    commands
                        .iter()
                        .filter_map(|command| command.as_str().map(str::to_string))
                        .collect::<Vec<_>>()
                })
            })
        })
        .unwrap_or_default()
}

fn calling_data_for_tool(tc: &ToolCallResponse) -> AgenticToolCallData {
    if search::search_tool_called(&tc.function.name) {
        let query = serde_json::from_str::<serde_json::Value>(&tc.function.arguments)
            .ok()
            .and_then(|v| {
                v.get("query")
                    .and_then(|q| q.as_str())
                    .map(|s| s.to_string())
            });
        AgenticToolCallData::WebSearch {
            query,
            results_count: None,
            sources: Vec::new(),
        }
    } else if is_read_file_tool(&tc.function.name)
        || is_list_files_tool(&tc.function.name)
        || is_surface_outputs_tool(&tc.function.name)
    {
        AgenticToolCallData::Custom {
            arguments: tc.function.arguments.clone(),
            content: String::new(),
        }
    } else if is_code_exec_tool(&tc.function.name) {
        let code = serde_json::from_str::<serde_json::Value>(&tc.function.arguments)
            .ok()
            .and_then(|v| {
                v.get("code")
                    .and_then(|c| c.as_str())
                    .map(|s| s.to_string())
            });
        AgenticToolCallData::CodeExecution {
            code,
            stdout: None,
            stderr: None,
            exception: None,
            images: vec![],
            video_frame_count: None,
            video_frames: vec![],
            working_directory: None,
            execution_time_ms: None,
        }
    } else if is_shell_tool(&tc.function.name) {
        AgenticToolCallData::Shell {
            commands: shell_commands_from_args(&tc.function.arguments),
            stdout: None,
            stderr: None,
            exit_code: None,
            status: None,
            working_directory: None,
            timed_out: None,
        }
    } else {
        AgenticToolCallData::Custom {
            arguments: tc.function.arguments.clone(),
            content: String::new(),
        }
    }
}

fn tool_arguments(tc: &ToolCallResponse) -> Value {
    serde_json::from_str(&tc.function.arguments)
        .unwrap_or_else(|_| Value::String(tc.function.arguments.clone()))
}

fn tool_metadata_for(ctx: &DispatchCtx<'_>, tc: &ToolCallResponse) -> AgentToolMetadata {
    let name = &tc.function.name;
    if is_read_file_tool(name) || is_list_files_tool(name) {
        AgentToolMetadata {
            source: AgentToolSource::BuiltIn,
            kind: AgentToolKind::File,
            label: "File access".to_string(),
        }
    } else if is_surface_outputs_tool(name) {
        AgentToolMetadata {
            source: AgentToolSource::BuiltIn,
            kind: AgentToolKind::File,
            label: "File outputs".to_string(),
        }
    } else if is_code_exec_tool(name) {
        AgentToolMetadata {
            source: AgentToolSource::BuiltIn,
            kind: AgentToolKind::CodeExecution,
            label: "Python code".to_string(),
        }
    } else if search::search_tool_called(name) {
        AgentToolMetadata {
            source: AgentToolSource::BuiltIn,
            kind: AgentToolKind::WebSearch,
            label: if name == search::SEARCH_TOOL_NAME {
                "Web search".to_string()
            } else {
                "Web page extraction".to_string()
            },
        }
    } else if is_shell_tool(name) {
        AgentToolMetadata {
            source: AgentToolSource::BuiltIn,
            kind: AgentToolKind::Shell,
            label: "Shell command".to_string(),
        }
    } else if let Some(callback) = ctx.engine.tool_callbacks.get(name) {
        AgentToolMetadata {
            source: callback.source.clone(),
            kind: AgentToolKind::Custom,
            label: name.clone(),
        }
    } else if ctx.dispatch_url.is_some() {
        AgentToolMetadata {
            source: AgentToolSource::External,
            kind: AgentToolKind::External,
            label: name.clone(),
        }
    } else {
        AgentToolMetadata {
            source: AgentToolSource::User,
            kind: AgentToolKind::Custom,
            label: name.clone(),
        }
    }
}

async fn call_agent_approval_callback(
    callback: AgentToolApprovalCallback,
    approval: AgentToolApproval,
) -> AgentToolApprovalDecision {
    match tokio::task::spawn_blocking(move || callback(&approval)).await {
        Ok(decision) => decision,
        Err(_) => AgentToolApprovalDecision::deny_with_message(
            "Agent action requires approval, but the approval handler failed.",
        ),
    }
}

async fn call_agent_approval_handler(
    handler: AgentToolApprovalHandler,
    approval: AgentToolApproval,
) -> AgentToolApprovalDecision {
    match handler {
        AgentToolApprovalHandler::Sync(callback) => {
            call_agent_approval_callback(callback, approval).await
        }
        AgentToolApprovalHandler::Async(callback) => {
            match tokio::spawn(async move { callback(approval).await }).await {
                Ok(decision) => decision,
                Err(_) => AgentToolApprovalDecision::deny_with_message(
                    "Agent action requires approval, but the approval handler failed.",
                ),
            }
        }
    }
}

async fn approve_agent_tool(
    ctx: &DispatchCtx<'_>,
    tc: &ToolCallResponse,
    round: usize,
) -> AgentToolApprovalDecision {
    let tool = tool_metadata_for(ctx, tc);
    let message = match ctx.agent_permission {
        AgentPermission::Auto => return AgentToolApprovalDecision::approve(),
        AgentPermission::Deny => format!("{} was denied by policy.", tool.label),
        AgentPermission::Ask => {
            if ctx
                .engine
                .session_store
                .lock()
                .unwrap()
                .agent_actions_approved(ctx.session_id)
            {
                return AgentToolApprovalDecision::approve();
            }
            let Some(handler) = &ctx.agent_approval_handler else {
                return AgentToolApprovalDecision::deny_with_message(
                    "Agent action requires approval, but no approval handler is configured.",
                );
            };
            let approval = AgentToolApproval {
                approval_id: format!("appr_{}", uuid::Uuid::new_v4().simple()),
                session_id: ctx.session_id.to_string(),
                round,
                tool,
                arguments: tool_arguments(tc),
            };
            if let Some(notifier) = &ctx.tool_call_ctx.agent_approval_notifier {
                notifier(mistralrs_mcp::AgentToolApprovalRequest {
                    approval_id: approval.approval_id.clone(),
                    session_id: approval.session_id.clone(),
                    round: approval.round,
                    tool: approval.tool.clone(),
                    arguments: approval.arguments.clone(),
                });
            }
            let decision = call_agent_approval_handler(handler.clone(), approval).await;
            if decision.approve && decision.remember_for_session {
                ctx.engine
                    .session_store
                    .lock()
                    .unwrap()
                    .approve_agent_actions(ctx.session_id.to_string());
            }
            return decision;
        }
    };
    AgentToolApprovalDecision::deny_with_message(message)
}

fn denied_tool_result(
    mut request: NormalRequest,
    tc: &ToolCallResponse,
    message: String,
) -> (NormalRequest, AgenticToolCallData, Vec<File>) {
    let messages = get_messages_mut(&mut request);
    append_assistant_tool_call(messages, tc);
    let content = serde_json::json!({
        "status": "denied",
        "exception": message,
    })
    .to_string();
    append_tool_response(messages, &tc.function.name, content.clone());
    request.tool_choice = Some(ToolChoice::Auto);

    let data = if is_read_file_tool(&tc.function.name)
        || is_list_files_tool(&tc.function.name)
        || is_surface_outputs_tool(&tc.function.name)
    {
        AgenticToolCallData::Custom {
            arguments: String::new(),
            content,
        }
    } else if is_code_exec_tool(&tc.function.name) {
        AgenticToolCallData::CodeExecution {
            code: None,
            stdout: None,
            stderr: None,
            exception: Some(message),
            images: vec![],
            video_frame_count: None,
            video_frames: vec![],
            working_directory: None,
            execution_time_ms: None,
        }
    } else if is_shell_tool(&tc.function.name) {
        AgenticToolCallData::Shell {
            commands: shell_commands_from_args(&tc.function.arguments),
            stdout: None,
            stderr: Some(message),
            exit_code: None,
            status: Some("denied".to_string()),
            working_directory: None,
            timed_out: Some(false),
        }
    } else {
        AgenticToolCallData::Custom {
            arguments: String::new(),
            content,
        }
    };

    (request, data, Vec::new())
}

pub(super) fn registered_tool_active_for_request(
    name: &str,
    enable_code_execution: bool,
    enable_shell: bool,
) -> bool {
    if is_shell_tool(name) {
        enable_shell
    } else if is_code_exec_tool(name) {
        enable_code_execution
    } else {
        true
    }
}

fn shell_completion_data(arguments: &str, content: &str) -> AgenticToolCallData {
    let val = serde_json::from_str::<serde_json::Value>(content).ok();
    AgenticToolCallData::Shell {
        commands: val
            .as_ref()
            .and_then(|v| v.get("commands"))
            .and_then(|commands| {
                commands.as_array().map(|commands| {
                    commands
                        .iter()
                        .filter_map(|command| command.as_str().map(str::to_string))
                        .collect::<Vec<_>>()
                })
            })
            .filter(|commands| !commands.is_empty())
            .unwrap_or_else(|| shell_commands_from_args(arguments)),
        stdout: val
            .as_ref()
            .and_then(|v| v.get("stdout"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        stderr: val
            .as_ref()
            .and_then(|v| v.get("stderr"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        exit_code: val
            .as_ref()
            .and_then(|v| v.get("exit_code"))
            .and_then(|v| v.as_i64()),
        status: val
            .as_ref()
            .and_then(|v| v.get("status"))
            .and_then(|v| v.as_str())
            .map(str::to_string),
        working_directory: val
            .as_ref()
            .and_then(|v| v.get("working_directory"))
            .and_then(|v| v.as_str())
            .map(str::to_string),
        timed_out: val
            .as_ref()
            .and_then(|v| v.get("timed_out"))
            .and_then(|v| v.as_bool()),
    }
}

/// Per-loop dispatch context. Borrows data owned by the loop's task; round/tc/visible_req are passed alongside.
struct DispatchCtx<'a> {
    engine: &'a Arc<Engine>,
    web_search_options: Option<&'a WebSearchOptions>,
    dispatch_url: Option<&'a str>,
    supports_vision: bool,
    supports_video: bool,
    tool_call_ctx: &'a mistralrs_mcp::ToolCallContext,
    run_id: &'a str,
    turn: usize,
    session_id: &'a str,
    required_files: &'a [RequestedFile],
    agent_permission: AgentPermission,
    agent_approval_handler: Option<AgentToolApprovalHandler>,
}

fn web_search_metadata(content: &str) -> (Option<usize>, Vec<String>) {
    let Ok(value) = serde_json::from_str::<Value>(content) else {
        return (None, Vec::new());
    };

    let results_count = value.get("output").and_then(|output| {
        if let Some(results) = output.as_array() {
            Some(results.len())
        } else if output.is_string() {
            Some(1)
        } else {
            None
        }
    });

    let sources = value
        .get("sources")
        .and_then(|sources| sources.as_array())
        .map(|sources| {
            sources
                .iter()
                .filter_map(|source| source.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_else(|| {
            value
                .get("output")
                .and_then(|output| output.as_array())
                .map(|results| {
                    search::source_domains(
                        results
                            .iter()
                            .filter_map(|result| result.get("url").and_then(|url| url.as_str())),
                    )
                })
                .unwrap_or_default()
        });

    (results_count, sources)
}

fn extraction_sources(tc: &ToolCallResponse) -> Vec<String> {
    serde_json::from_str::<Value>(&tc.function.arguments)
        .ok()
        .and_then(|value| {
            value
                .get("url")
                .and_then(|url| url.as_str())
                .map(|url| search::source_domains([url]))
        })
        .unwrap_or_default()
}

async fn do_search(
    engine: Arc<Engine>,
    mut request: NormalRequest,
    tc: &ToolCallResponse,
    opts: &WebSearchOptions,
) -> (NormalRequest, AgenticToolCallData, Vec<File>) {
    let messages = get_messages_mut(&mut request);
    append_assistant_tool_call(messages, tc);

    let result = tool_dispatch::execute_search(&engine, tc, opts).await;

    let (results_count, sources) = web_search_metadata(&result.content);

    let data = AgenticToolCallData::WebSearch {
        query: None, // already sent in Calling phase
        results_count,
        sources,
    };
    append_tool_response(messages, &tc.function.name, result.content);

    request.tool_choice = Some(ToolChoice::Auto);
    (request, data, Vec::new())
}

async fn do_extraction(
    engine: Arc<Engine>,
    mut request: NormalRequest,
    tc: &ToolCallResponse,
    opts: &WebSearchOptions,
) -> (NormalRequest, AgenticToolCallData, Vec<File>) {
    let messages = get_messages_mut(&mut request);
    append_assistant_tool_call(messages, tc);

    let result = tool_dispatch::execute_extraction(&engine, tc, opts).await;
    let data = AgenticToolCallData::WebSearch {
        query: None,
        results_count: Some(1),
        sources: extraction_sources(tc),
    };
    append_tool_response(messages, &tc.function.name, result.content);

    request.tool_choice = Some(ToolChoice::Auto);
    (request, data, Vec::new())
}

async fn do_custom_tool(
    ctx: &DispatchCtx<'_>,
    mut request: NormalRequest,
    tc: &ToolCallResponse,
    round: usize,
) -> (NormalRequest, AgenticToolCallData, Vec<File>) {
    let messages = get_messages_mut(&mut request);
    append_assistant_tool_call(messages, tc);

    // Merge required files into `outputs` so the tool surfaces them even if the model omitted them.
    let dispatched_tc;
    let dispatched_ref: &ToolCallResponse = if (is_code_exec_tool(&tc.function.name)
        || is_shell_tool(&tc.function.name))
        && !ctx.required_files.is_empty()
    {
        dispatched_tc = merge_required_outputs_into_args(tc, ctx.required_files);
        &dispatched_tc
    } else {
        tc
    };

    let mut tool_call_ctx;
    let dispatch_tool_ctx =
        if is_code_exec_tool(&tc.function.name) || is_shell_tool(&tc.function.name) {
            tool_call_ctx = ctx.tool_call_ctx.clone();
            tool_call_ctx.round = Some(round);
            tool_call_ctx.tool_name = Some(tc.function.name.clone());
            &tool_call_ctx
        } else {
            ctx.tool_call_ctx
        };

    let result = tool_dispatch::execute_custom_tool(ctx.engine, dispatched_ref, dispatch_tool_ctx);

    let files: Vec<File> = result
        .files
        .iter()
        .enumerate()
        .map(|(idx, tf)| tool_file_to_file(tf, ctx.run_id, round, ctx.turn, idx, &tc.function.name))
        .collect();

    let is_code_exec = is_code_exec_tool(&tc.function.name);
    let data = if is_code_exec {
        let val = serde_json::from_str::<serde_json::Value>(&result.content).ok();
        AgenticToolCallData::CodeExecution {
            code: None, // already sent in Calling phase
            stdout: val
                .as_ref()
                .and_then(|v| v.get("stdout"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string()),
            stderr: val
                .as_ref()
                .and_then(|v| v.get("stderr"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string()),
            exception: val
                .as_ref()
                .and_then(|v| v.get("exception"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string()),
            images: result.images.clone(),
            video_frame_count: if result.video_frames.is_empty() {
                None
            } else {
                Some(result.video_frames.len())
            },
            video_frames: result.video_frames.clone(),
            working_directory: val
                .as_ref()
                .and_then(|v| v.get("working_directory"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string()),
            execution_time_ms: val
                .as_ref()
                .and_then(|v| v.get("execution_time_ms"))
                .and_then(|v| v.as_u64()),
        }
    } else if is_surface_outputs_tool(&tc.function.name) {
        AgenticToolCallData::Custom {
            arguments: tc.function.arguments.clone(),
            content: result.content.clone(),
        }
    } else if is_shell_tool(&tc.function.name) {
        shell_completion_data(&tc.function.arguments, &result.content)
    } else {
        AgenticToolCallData::Custom {
            arguments: String::new(), // already sent in Calling phase
            content: result.content.clone(),
        }
    };

    let composed_content = compose_tool_response_with_files(&result.content, &files);

    let has_multimodal = !result.images.is_empty() || !result.video_frames.is_empty();
    if !has_multimodal {
        let messages = get_messages_mut(&mut request);
        append_tool_response(messages, &tc.function.name, composed_content);
    } else {
        append_multimodal_tool_response(
            &mut request,
            &tc.function.name,
            composed_content,
            result.images,
            result.video_frames,
            ctx.supports_vision,
            ctx.supports_video,
        );
    }

    request.tool_choice = Some(ToolChoice::Auto);
    (request, data, files)
}

fn do_http_tool(
    mut request: NormalRequest,
    tc: &ToolCallResponse,
    url: &str,
) -> (NormalRequest, AgenticToolCallData, Vec<File>) {
    let messages = get_messages_mut(&mut request);
    append_assistant_tool_call(messages, tc);

    let result = tool_dispatch::execute_http_tool(tc, url);
    let data = AgenticToolCallData::Custom {
        arguments: String::new(),
        content: result.content.clone(),
    };
    append_tool_response(messages, &tc.function.name, result.content);

    request.tool_choice = Some(ToolChoice::Auto);
    (request, data, Vec::new())
}

enum ToolRoute<'a> {
    ReadFile,
    ListFiles,
    Search(&'a WebSearchOptions),
    Extraction(&'a WebSearchOptions),
    Callback,
    Http(&'a str),
}

/// `None` when nothing on the server runs `name`, so the call goes back to the client unapproved.
fn tool_route<'a>(
    name: &str,
    tool_callbacks: &ToolCallbacksWithTools,
    web_search_options: Option<&'a WebSearchOptions>,
    dispatch_url: Option<&'a str>,
) -> Option<ToolRoute<'a>> {
    if is_read_file_tool(name) {
        return Some(ToolRoute::ReadFile);
    }
    if is_list_files_tool(name) {
        return Some(ToolRoute::ListFiles);
    }
    if search::search_tool_called(name) {
        let opts = web_search_options?;
        return Some(if name == search::SEARCH_TOOL_NAME {
            ToolRoute::Search(opts)
        } else {
            ToolRoute::Extraction(opts)
        });
    }
    if tool_callbacks.contains_key(name) {
        return Some(ToolRoute::Callback);
    }
    dispatch_url.map(ToolRoute::Http)
}

impl<'a> DispatchCtx<'a> {
    fn route(&self, name: &str) -> Option<ToolRoute<'a>> {
        tool_route(
            name,
            &self.engine.tool_callbacks,
            self.web_search_options,
            self.dispatch_url,
        )
    }
}

async fn dispatch_tool(
    ctx: &DispatchCtx<'_>,
    visible_req: NormalRequest,
    tc: &ToolCallResponse,
    round: usize,
    route: ToolRoute<'_>,
) -> (NormalRequest, AgenticToolCallData, Vec<File>) {
    let approval = approve_agent_tool(ctx, tc, round).await;
    if !approval.approve {
        let message = approval
            .message
            .unwrap_or_else(|| "Agent action was denied.".to_string());
        return denied_tool_result(visible_req, tc, message);
    }
    match route {
        ToolRoute::ReadFile => do_read_file(visible_req, tc, &ctx.engine.file_store),
        ToolRoute::ListFiles => {
            do_list_files(visible_req, tc, &ctx.engine.file_store, ctx.session_id)
        }
        ToolRoute::Search(opts) => do_search(ctx.engine.clone(), visible_req, tc, opts).await,
        ToolRoute::Extraction(opts) => {
            do_extraction(ctx.engine.clone(), visible_req, tc, opts).await
        }
        ToolRoute::Callback => do_custom_tool(ctx, visible_req, tc, round).await,
        ToolRoute::Http(url) => do_http_tool(visible_req, tc, url),
    }
}

/// Store full file bodies and emit wire-elided clones on the user channel. Truncated bodies stay fetchable via the store.
async fn emit_files(
    engine: &Engine,
    session_id: &str,
    files: Vec<File>,
    sender: &tokio::sync::mpsc::Sender<Response>,
) {
    for f in files {
        let wire = f.elide_for_wire();
        engine.file_store.insert(f, Some(session_id.to_string()));
        let _ = sender.send(Response::File(wire)).await;
    }
}

struct StreamRound {
    final_chunk: Option<ChatCompletionChunkResponse>,
    reasoning_content: String,
}

/// Holds back the finish-reason chunk so a tool round doesn't end the client's stream. `None` means the request is over.
async fn relay_stream_round(
    receiver: &mut tokio::sync::mpsc::Receiver<Response>,
    user_sender: &tokio::sync::mpsc::Sender<Response>,
    usage_accumulator: &mut AgenticUsageAccumulator,
) -> Option<StreamRound> {
    let mut reasoning_content = String::new();
    loop {
        let resp = match recv_or_client_disconnect(receiver, user_sender).await {
            Ok(Some(resp)) => resp,
            Ok(None) => {
                return Some(StreamRound {
                    final_chunk: None,
                    reasoning_content,
                })
            }
            Err(ClientDisconnected) => return None,
        };
        let chunk = match forward_passthrough(resp, user_sender).await? {
            Response::Chunk(chunk) => chunk,
            other => {
                let _ = user_sender.send(other).await;
                return None;
            }
        };
        let first_choice = &chunk.choices[0];
        if let Some(delta) = &first_choice.delta.reasoning_content {
            reasoning_content.push_str(delta);
        }
        if first_choice.finish_reason.is_some() {
            if let Some(usage) = &chunk.usage {
                usage_accumulator.add(usage);
            }
            return Some(StreamRound {
                final_chunk: Some(chunk),
                reasoning_content,
            });
        }
        let _ = user_sender.send(Response::Chunk(chunk)).await;
    }
}

async fn send_final_chunk(
    mut final_chunk: ChatCompletionChunkResponse,
    usage_accumulator: &AgenticUsageAccumulator,
    session_id: &str,
    user_sender: &tokio::sync::mpsc::Sender<Response>,
) {
    if let Some(usage) = usage_accumulator.aggregate() {
        final_chunk.usage = Some(usage);
    }
    final_chunk.session_id = Some(session_id.to_string());
    let _ = user_sender.send(Response::Chunk(final_chunk)).await;
}

/// Drive tool-use rounds (search, code exec, custom tools) without recursion. Forwards every reply except the first probe.
pub(super) async fn agentic_loop(this: Arc<Engine>, mut request: NormalRequest) {
    let web_search_options = request.web_search_options.clone();
    let shell_options = request.shell_options.clone();
    let dispatch_url = request.tool_dispatch_url.clone();
    let code_execution_permission = request.code_execution_permission;
    let code_execution_approval_notifier = request.code_execution_approval_notifier.clone();
    let agent_permission = request.agent_permission.unwrap_or_default();
    let agent_approval_handler = request.agent_approval_handler.clone();
    let agent_approval_notifier = request.agent_approval_notifier.clone();
    let required_files: Vec<RequestedFile> = request.files.clone().unwrap_or_default();
    let input_files = request.input_files.clone();

    let run_id: String = uuid::Uuid::new_v4().simple().to_string()[..12].to_string();

    let mut session_id = request
        .session_id
        .clone()
        .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());

    {
        let mut store = this.session_store.lock().unwrap();
        let existing = if request.session_id.is_some() {
            store.get(&session_id).map(|e| (session_id.clone(), e))
        } else {
            let msgs = get_messages(&request);
            store.find_by_messages(msgs)
        };
        if let Some((matched_id, entry)) = existing {
            session_id = matched_id;
            super::agentic_session::splice_session_into_request(&mut request, &entry);
        }
    }

    for file in &input_files {
        this.file_store
            .insert(file.clone(), Some(session_id.clone()));
    }
    this.file_store.touch_session(&session_id);

    let turn = count_user_messages(&request);
    let injected_messages = inject_context_messages(&mut request);

    let modalities = {
        let pipeline = get_mut_arcmutex!(this.pipeline);
        pipeline.get_metadata().modalities.clone()
    };
    let supports_vision = modalities.input.contains(&SupportedModality::Vision);
    let supports_video = modalities.input.contains(&SupportedModality::Video);

    let user_sender = request.response.clone();
    let is_streaming = request.is_streaming;

    let mut probe = request.clone();
    if let Some(ref opts) = web_search_options {
        probe
            .tools
            .get_or_insert_with(Vec::new)
            .extend(search::get_search_tools(opts).unwrap());
    }

    if let Some(user_tools) = &probe.tools {
        for t in user_tools {
            if this.tool_callbacks.contains_key(&t.function.name) {
                let _ = user_sender
                    .send(Response::ValidationError(
                        format!(
                            "Tool '{}' conflicts with a registered internal tool. \
                             Internal tool names cannot be overridden.",
                            t.function.name
                        )
                        .into(),
                    ))
                    .await;
                return;
            }
        }
    }

    if !this.tool_callbacks.is_empty() {
        let tools = probe.tools.get_or_insert_with(Vec::new);

        for (name, callback_with_tool) in &this.tool_callbacks {
            if is_shell_tool(name) && !probe.enable_shell {
                continue;
            }
            if is_code_exec_tool(name)
                && !is_read_file_tool(name)
                && !is_list_files_tool(name)
                && !probe.enable_code_execution
            {
                continue;
            }
            if !tools.iter().any(|t| t.function.name == *name) {
                tools.push(callback_with_tool.tool.clone());
            }
        }
    }

    #[cfg(feature = "code-execution")]
    if !input_files.is_empty() {
        let tools = probe.tools.get_or_insert_with(Vec::new);
        if !tools
            .iter()
            .any(|t| t.function.name == mistralrs_code_exec::READ_FILE_TOOL_NAME)
        {
            tools.push(mistralrs_code_exec::build_read_file_tool());
        }
        if !tools
            .iter()
            .any(|t| t.function.name == mistralrs_code_exec::LIST_FILES_TOOL_NAME)
        {
            tools.push(mistralrs_code_exec::build_list_files_tool());
        }
    }

    if let Some(addendum) = required_files_tool_addendum(&required_files) {
        if let Some(tools) = probe.tools.as_mut() {
            for t in tools.iter_mut() {
                if is_code_exec_tool(&t.function.name) || is_shell_tool(&t.function.name) {
                    let desc = t.function.description.get_or_insert_with(String::new);
                    desc.push_str(&addendum);
                }
            }
        }
    }

    if probe.tool_choice.is_none() {
        probe.tool_choice = Some(ToolChoice::Auto);
    }
    probe.web_search_options = None;

    let mut visible_req = probe.clone();
    visible_req.response = user_sender.clone();

    let this_clone = this.clone();
    let agentic_run = this.idle.start_agentic_run();
    let handle = tokio::spawn(async move {
        let _agentic_run = agentic_run;
        let tool_call_ctx = mistralrs_mcp::ToolCallContext {
            session_id: Some(session_id.clone()),
            round: None,
            tool_name: None,
            agent_permission: Some(agent_permission),
            agent_approval_notifier,
            code_execution_permission,
            code_execution_approval_notifier,
            shell_options,
            input_files: input_files.iter().map(file_to_tool_input_file).collect(),
        };
        let dispatch_ctx = DispatchCtx {
            engine: &this_clone,
            web_search_options: web_search_options.as_ref(),
            dispatch_url: dispatch_url.as_deref(),
            supports_vision,
            supports_video,
            tool_call_ctx: &tool_call_ctx,
            run_id: &run_id,
            turn,
            session_id: &session_id,
            required_files: &required_files,
            agent_permission,
            agent_approval_handler,
        };

        let mut current = probe;
        let reasoning_budget = current.sampling_params.reasoning_max_tokens;
        let max_rounds = current.max_tool_rounds.unwrap_or(DEFAULT_MAX_TOOL_ROUNDS);
        let mut round = 0;
        let mut usage_accumulator = AgenticUsageAccumulator::default();

        loop {
            let (sender, mut receiver) = tokio::sync::mpsc::channel(1);
            current.response = sender;
            current.sampling_params.reasoning_max_tokens =
                usage_accumulator.remaining_reasoning_tokens(reasoning_budget);

            // Prevent the inner probe from re-entering the agentic loop or being rejected
            // by the files-without-agentic-surface guard in `add_request`.
            current.web_search_options = None;
            current.enable_code_execution = false;
            current.enable_shell = false;
            current.shell_options = None;
            current.max_tool_rounds = AGENTIC_LOOP_REENTRY_SENTINEL;
            current.tool_dispatch_url = None;
            current.files = None;
            current.input_files = Vec::new();
            let _ = this_clone
                .tx
                .send(crate::request::Request::Normal(Box::new(current)))
                .await;

            if !is_streaming {
                let resp = match recv_or_client_disconnect(&mut receiver, &user_sender).await {
                    Ok(Some(resp)) => resp,
                    Ok(None) => {
                        tracing::warn!("Engine closed without sending a response.");
                        return;
                    }
                    Err(_) => return,
                };
                let Some(resp) = forward_passthrough(resp, &user_sender).await else {
                    return;
                };
                let done = match resp {
                    Response::Done(done) => done,
                    _ => {
                        let _ = user_sender.send(resp).await;
                        return;
                    }
                };
                usage_accumulator.add(&done.usage);

                let tc_opt = match &done.choices[0].message.tool_calls {
                    Some(calls) if !calls.is_empty() => {
                        if calls.len() > 1 {
                            tracing::warn!(
                                "Model returned {} tool calls; executing only the first.",
                                calls.len()
                            );
                        }
                        Some(&calls[0])
                    }
                    _ => None,
                };

                let routed = tc_opt
                    .filter(|_| round < max_rounds)
                    .and_then(|tc| Some((tc, dispatch_ctx.route(&tc.function.name)?)));
                let Some((tc, route)) = routed else {
                    save_session(&this_clone, &session_id, &visible_req, injected_messages);
                    let mut final_resp = done.clone();
                    if let Some(usage) = usage_accumulator.aggregate() {
                        final_resp.usage = usage;
                    }
                    final_resp.session_id = Some(session_id.clone());
                    let _ = user_sender.send(Response::Done(final_resp)).await;
                    return;
                };

                let _ = user_sender
                    .send(Response::AgenticToolCallProgress {
                        round,
                        tool_name: tc.function.name.clone(),
                        phase: AgenticToolCallPhase::Calling(calling_data_for_tool(tc)),
                    })
                    .await;
                tokio::task::yield_now().await;

                let (mut next_visible, complete_data, files) =
                    dispatch_tool(&dispatch_ctx, visible_req.clone(), tc, round, route).await;
                attach_reasoning_to_latest_assistant_tool_call(
                    get_messages_mut(&mut next_visible),
                    done.choices[0].message.reasoning_content.as_deref(),
                );

                emit_files(&this_clone, &session_id, files, &user_sender).await;

                let _ = user_sender
                    .send(Response::AgenticToolCallProgress {
                        round,
                        tool_name: tc.function.name.clone(),
                        phase: AgenticToolCallPhase::Complete(complete_data),
                    })
                    .await;

                round += 1;

                visible_req = next_visible.clone();
                visible_req.response = user_sender.clone();
                current = visible_req.clone();
            } else {
                let Some(stream_round) =
                    relay_stream_round(&mut receiver, &user_sender, &mut usage_accumulator).await
                else {
                    return;
                };

                let Some(final_chunk) = stream_round.final_chunk else {
                    tracing::warn!("Engine closed without sending a final chunk.");
                    save_session(&this_clone, &session_id, &visible_req, injected_messages);
                    break;
                };

                let tc_opt = match &final_chunk.choices[0].delta.tool_calls {
                    Some(calls) if !calls.is_empty() => {
                        if calls.len() > 1 {
                            tracing::warn!(
                                "Model returned {} tool calls; executing only the first.",
                                calls.len()
                            );
                        }
                        Some(&calls[0])
                    }
                    _ => None,
                };

                let routed = tc_opt
                    .filter(|_| round < max_rounds)
                    .and_then(|tc| Some((tc, dispatch_ctx.route(&tc.function.name)?)));
                let Some((tc, route)) = routed else {
                    save_session(&this_clone, &session_id, &visible_req, injected_messages);
                    send_final_chunk(final_chunk, &usage_accumulator, &session_id, &user_sender)
                        .await;
                    break;
                };

                let _ = user_sender
                    .send(Response::AgenticToolCallProgress {
                        round,
                        tool_name: tc.function.name.clone(),
                        phase: AgenticToolCallPhase::Calling(calling_data_for_tool(tc)),
                    })
                    .await;
                tokio::task::yield_now().await;

                let (mut next_visible, complete_data, files) =
                    dispatch_tool(&dispatch_ctx, visible_req.clone(), tc, round, route).await;
                attach_reasoning_to_latest_assistant_tool_call(
                    get_messages_mut(&mut next_visible),
                    Some(&stream_round.reasoning_content),
                );

                emit_files(&this_clone, &session_id, files, &user_sender).await;

                let _ = user_sender
                    .send(Response::AgenticToolCallProgress {
                        round,
                        tool_name: tc.function.name.clone(),
                        phase: AgenticToolCallPhase::Complete(complete_data),
                    })
                    .await;

                round += 1;

                visible_req = next_visible.clone();
                visible_req.response = user_sender.clone();
                current = visible_req.clone();
            }
        }
    });

    get_mut_arcmutex!(this.handles).push(handle);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        engine::agentic_session::{splice_session_into_request, AgenticSessionStore},
        files::{FileSource, FILE_PURPOSE_USER_DATA},
        tools::ToolCallType,
        CalledFunction, ChunkChoice, Delta, SamplingParams,
    };

    fn weather_call() -> ToolCallResponse {
        ToolCallResponse {
            index: 0,
            id: "call-1".to_string(),
            tp: ToolCallType::Function,
            function: CalledFunction {
                name: "get_weather".to_string(),
                arguments: r#"{"city":"Paris"}"#.to_string(),
            },
        }
    }

    fn text_message(role: &str, content: &str) -> IndexMap<String, MessageContent> {
        IndexMap::from([
            ("role".to_string(), Either::Left(role.to_string())),
            ("content".to_string(), Either::Left(content.to_string())),
        ])
    }

    fn role(message: &IndexMap<String, MessageContent>) -> &str {
        match message.get("role") {
            Some(Either::Left(role)) => role,
            _ => "",
        }
    }

    fn chunk(
        content: Option<&str>,
        tool_calls: Option<Vec<ToolCallResponse>>,
        finish_reason: Option<&str>,
    ) -> ChatCompletionChunkResponse {
        ChatCompletionChunkResponse {
            id: "chunk".to_string(),
            choices: vec![ChunkChoice {
                finish_reason: finish_reason.map(str::to_string),
                stop_sequence: None,
                index: 0,
                delta: Delta {
                    audio: None,
                    content: content.map(str::to_string),
                    role: "assistant".to_string(),
                    tool_calls,
                    reasoning_content: None,
                },
                logprobs: None,
            }],
            created: 0,
            model: "test".to_string(),
            system_fingerprint: String::new(),
            object: "chat.completion.chunk".to_string(),
            usage: None,
            adapter_generation: None,
            session_id: None,
        }
    }

    #[tokio::test]
    async fn streaming_tool_call_chunk_reaches_client_when_loop_stops() {
        let (engine_sender, mut engine_receiver) = tokio::sync::mpsc::channel(2);
        let (user_sender, mut user_receiver) = tokio::sync::mpsc::channel(2);
        engine_sender
            .send(Response::Chunk(chunk(Some("Checking."), None, None)))
            .await
            .unwrap();
        engine_sender
            .send(Response::Chunk(chunk(
                None,
                Some(vec![weather_call()]),
                Some("tool_calls"),
            )))
            .await
            .unwrap();

        let mut usage = AgenticUsageAccumulator::default();
        let round = relay_stream_round(&mut engine_receiver, &user_sender, &mut usage)
            .await
            .unwrap();
        let Ok(Response::Chunk(text)) = user_receiver.try_recv() else {
            panic!("text chunk was not forwarded");
        };
        assert_eq!(text.choices[0].delta.content.as_deref(), Some("Checking."));
        assert!(user_receiver.try_recv().is_err());

        send_final_chunk(
            round.final_chunk.unwrap(),
            &usage,
            "session-1",
            &user_sender,
        )
        .await;
        let Ok(Response::Chunk(last)) = user_receiver.try_recv() else {
            panic!("final chunk was not sent");
        };
        assert_eq!(last.choices[0].finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(
            last.choices[0].delta.tool_calls.as_ref().unwrap()[0]
                .function
                .name,
            "get_weather"
        );
        assert_eq!(last.session_id.as_deref(), Some("session-1"));
    }

    #[test]
    fn agentic_rounds_share_reasoning_budget_and_accumulate_usage() {
        const BUDGET: usize = 5;
        let mut group = crate::sequence::SequenceGroup::new(1, false, true, None);
        group.total_prompt_toks = 10;
        group.total_toks = 16;
        let mut accumulator = AgenticUsageAccumulator::default();
        for (reasoning_tokens, remaining) in [(Some(2), 3), (None, 3), (Some(3), 0)] {
            group.reasoning_tokens = reasoning_tokens;
            accumulator.add(&group.get_usage());
            assert_eq!(
                accumulator.remaining_reasoning_tokens(Some(BUDGET)),
                Some(remaining)
            );
        }
        assert_eq!(accumulator.remaining_reasoning_tokens(None), None);

        let usage = accumulator.aggregate().unwrap();
        assert_eq!(usage.prompt_tokens, 30);
        assert_eq!(usage.completion_tokens, 18);
        assert_eq!(usage.total_tokens, 48);
        assert_eq!(usage.completion_tokens_details.unwrap().reasoning_tokens, 5);
    }

    #[test]
    fn client_only_tool_has_no_server_route() {
        const DISPATCH_URL: &str = "http://localhost:9000/tools";
        let callbacks = ToolCallbacksWithTools::new();
        assert!(tool_route("lookup_order", &callbacks, None, None).is_none());
        assert!(matches!(
            tool_route("lookup_order", &callbacks, None, Some(DISPATCH_URL)),
            Some(ToolRoute::Http(DISPATCH_URL))
        ));
    }

    #[test]
    fn session_with_input_files_restores_tool_history() {
        let (sender, _receiver) = tokio::sync::mpsc::channel(1);
        let request = |messages| {
            NormalRequest::new_simple(
                RequestMessage::Chat {
                    messages,
                    enable_thinking: None,
                    reasoning_effort: None,
                },
                SamplingParams::deterministic(),
                sender.clone(),
                0,
                None,
                None,
            )
        };
        let question = text_message("user", "What's the weather in notes.txt's city?");

        let mut first = request(vec![question.clone()]);
        first.input_files = vec![File::from_bytes(
            File::make_upload_id(),
            "notes.txt".to_string(),
            None,
            FILE_PURPOSE_USER_DATA.to_string(),
            FileSource {
                tool: "upload".to_string(),
                round: 0,
                turn: 0,
            },
            b"Paris".to_vec(),
        )];
        let injected = inject_context_messages(&mut first);
        assert_eq!(injected, 1);
        let messages = get_messages_mut(&mut first);
        append_assistant_tool_call(messages, &weather_call());
        append_tool_response(messages, "get_weather", "sunny".to_string());

        let mut store = AgenticSessionStore::new();
        store.save("session-1".to_string(), session_entry(&first, injected));

        let mut next = request(vec![
            question,
            text_message("assistant", "It's sunny in Paris."),
            text_message("user", "Thanks!"),
        ]);
        let (_, entry) = store
            .find_by_messages(get_messages(&next))
            .expect("session should match the client's messages");
        splice_session_into_request(&mut next, &entry);

        let messages = get_messages(&next);
        let roles: Vec<&str> = messages.iter().map(role).collect();
        assert_eq!(roles, ["user", "assistant", "tool", "assistant", "user"]);
        assert!(messages[1].contains_key("tool_calls"));
    }

    #[tokio::test]
    async fn client_disconnect_drops_the_internal_response_bridge() {
        let (user_sender, user_receiver) = tokio::sync::mpsc::channel(1);
        let (internal_sender, mut internal_receiver) = tokio::sync::mpsc::channel::<usize>(1);

        let task = tokio::spawn(async move {
            recv_or_client_disconnect(&mut internal_receiver, &user_sender).await
        });
        tokio::task::yield_now().await;
        assert!(!internal_sender.is_closed());

        drop(user_receiver);
        assert_eq!(task.await.unwrap(), Err(ClientDisconnected));
        assert!(internal_sender.is_closed());
    }

    #[test]
    fn assistant_tool_call_history_preserves_reasoning() {
        let mut messages = Vec::new();
        append_assistant_tool_call(&mut messages, &weather_call());

        attach_reasoning_to_latest_assistant_tool_call(&mut messages, Some("Need weather"));

        assert_eq!(
            messages[0].get("reasoning_content"),
            Some(&Either::Left("Need weather".to_string()))
        );
    }
}
