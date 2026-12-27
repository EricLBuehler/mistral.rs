//! ## Responses API functionality and route handlers.
//!
//! This module implements the OpenResponses API specification.
//! See: <https://www.openresponses.org/>

use std::{
    collections::HashMap,
    pin::Pin,
    sync::Arc,
    task::Poll,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use anyhow::Result;
use axum::{
    extract::{rejection::JsonRejection, Json, Path, State},
    http::StatusCode,
    response::{
        sse::{Event, KeepAlive, KeepAliveStream},
        IntoResponse, Sse,
    },
    Extension,
};
use either::Either;
use mistralrs_core::{
    AgenticToolCallData, AgenticToolCallPhase, ChatCompletionResponse, MistralRs, Request, Response,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::mpsc::{Receiver, Sender};
use utoipa::{
    openapi::{schema::SchemaType, ArrayBuilder, ObjectBuilder, OneOfBuilder, RefOr, Schema, Type},
    PartialSchema, ToSchema,
};
use uuid::Uuid;

use crate::{
    background_tasks::get_background_task_manager,
    cached_responses::get_response_cache,
    chat_completion::{parse_request as parse_chat_request, ChatCompletionParseContext},
    completion_core::{
        handle_completion_error, handle_completion_validation_error, BaseCompletionResponder,
    },
    handler_core::{
        create_response_channel, openai_error_from_error, openai_error_response,
        send_request_with_model, ApiError, ApiErrorKind, ModelErrorMessage,
        CONTEXT_LENGTH_EXCEEDED_CODE,
    },
    lora_adapters::resolve_lora_adapter_model,
    openai::{
        AdapterSelection, ChatCompletionRequest, Message, MessageContent, OpenAiNamespaceEntry,
        OpenAiTool, OpenAiToolSurface, ToolCall,
    },
    responses_types::{
        content::{Annotation, OutputContent},
        enums::{ItemStatus, ResponseStatus},
        events::StreamingState,
        items::{InputItem, MessageContentParam, OutputItem, ShellCallOutputPart},
        resource::{IncompleteDetails, ResponseError, ResponseResource, ResponseUsage},
    },
    skills::SkillStore,
    streaming::{get_keep_alive_interval, observe_response, DoneState, StreamOutcomeHandle},
    types::{ExtractedMistralRsState, OnDoneCallback, SharedMistralRsState},
};

/// Input type for OpenResponses API requests
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum OpenResponsesInput {
    /// Simple string input
    Text(String),
    /// Array of input items (OpenResponses format)
    Items(Vec<InputItem>),
}

impl PartialSchema for OpenResponsesInput {
    fn schema() -> RefOr<Schema> {
        RefOr::T(Schema::OneOf(
            OneOfBuilder::new()
                .item(Schema::Object(
                    ObjectBuilder::new()
                        .schema_type(SchemaType::Type(Type::String))
                        .description(Some("Simple text input"))
                        .build(),
                ))
                .item(Schema::Array(
                    ArrayBuilder::new()
                        .items(InputItem::schema())
                        .description(Some("Array of input items (OpenResponses format)"))
                        .build(),
                ))
                .build(),
        ))
    }
}

impl ToSchema for OpenResponsesInput {
    fn schemas(
        schemas: &mut Vec<(
            String,
            utoipa::openapi::RefOr<utoipa::openapi::schema::Schema>,
        )>,
    ) {
        schemas.push((
            OpenResponsesInput::name().into(),
            OpenResponsesInput::schema(),
        ));
    }
}

impl OpenResponsesInput {
    /// Convert to Either for internal processing
    pub fn into_either(self) -> Either<Vec<Message>, String> {
        match self {
            OpenResponsesInput::Text(s) => Either::Right(s),
            OpenResponsesInput::Items(items) => {
                let messages = convert_input_items_to_messages(items);
                Either::Left(messages)
            }
        }
    }
}

const TEXT_PART_JOINER: &str = "\n\n";
const SYSTEM_ROLE: &str = "system";

/// Convert InputItem types to legacy Message format.
///
/// This function handles multimodal content including text, images, audio, and files.
fn convert_input_items_to_messages(items: Vec<InputItem>) -> Vec<Message> {
    use crate::responses_types::content::NormalizedInputContent;
    use crate::responses_types::items::TaggedInputItem;

    let mut messages = Vec::new();

    for item in items {
        // Normalize to TaggedInputItem for uniform processing
        match item.into_tagged() {
            TaggedInputItem::Message(msg_param) => {
                let content = match msg_param.content {
                    MessageContentParam::Text(text) => Some(MessageContent::from_text(text)),
                    MessageContentParam::Parts(parts) => {
                        // Handle multimodal content parts
                        let mut content_parts = Vec::new();
                        let mut has_non_text_content = false;

                        for part in parts {
                            // Normalize the content part to handle both OpenAI and OpenResponses formats
                            match part.into_normalized() {
                                NormalizedInputContent::Text { text } => {
                                    content_parts.push(MessageContent::text_part(text));
                                }
                                NormalizedInputContent::Image {
                                    image_url,
                                    image_data,
                                    detail,
                                } => {
                                    has_non_text_content = true;
                                    // Prefer image_url over image_data
                                    let url = if let Some(url) = image_url {
                                        url
                                    } else if let Some(data) = image_data {
                                        // Convert base64 data to data URL
                                        format!("data:image/png;base64,{}", data)
                                    } else {
                                        continue; // Skip if no image source
                                    };

                                    let image_part = if let Some(detail_level) = detail {
                                        let detail_str = match detail_level {
                                            crate::responses_types::enums::ImageDetail::Auto => {
                                                "auto"
                                            }
                                            crate::responses_types::enums::ImageDetail::Low => {
                                                "low"
                                            }
                                            crate::responses_types::enums::ImageDetail::High => {
                                                "high"
                                            }
                                        };
                                        MessageContent::image_url_part_with_detail(
                                            url,
                                            detail_str.to_string(),
                                        )
                                    } else {
                                        MessageContent::image_url_part(url)
                                    };
                                    content_parts.push(image_part);
                                }
                                NormalizedInputContent::Audio { data, format } => {
                                    has_non_text_content = true;
                                    let mut audio_part = std::collections::HashMap::new();
                                    audio_part.insert(
                                        "type".to_string(),
                                        crate::openai::MessageInnerContent(Either::Left(
                                            "input_audio".to_string(),
                                        )),
                                    );
                                    let mut audio_obj = std::collections::HashMap::new();
                                    audio_obj.insert("data".to_string(), data);
                                    audio_obj.insert("format".to_string(), format);
                                    audio_part.insert(
                                        "input_audio".to_string(),
                                        crate::openai::MessageInnerContent(Either::Right(
                                            audio_obj,
                                        )),
                                    );
                                    content_parts.push(audio_part);
                                }
                                NormalizedInputContent::File {
                                    file_id,
                                    file_data,
                                    file_url,
                                    filename,
                                } => {
                                    has_non_text_content = true;
                                    content_parts.push(MessageContent::file_part(
                                        file_id, file_data, file_url, filename,
                                    ));
                                }
                            }
                        }

                        if content_parts.is_empty() {
                            None
                        } else if !has_non_text_content {
                            // Text-only parts collapse to plain text so any role can carry them
                            let text = content_parts
                                .iter()
                                .filter_map(|part| match part.get("text").map(|v| &**v) {
                                    Some(Either::Left(text)) => Some(text.as_str()),
                                    _ => None,
                                })
                                .collect::<Vec<_>>()
                                .join(TEXT_PART_JOINER);
                            Some(MessageContent::from_text(text))
                        } else {
                            Some(MessageContent::from_parts(content_parts))
                        }
                    }
                };

                messages.push(Message {
                    audio: None,
                    content,
                    role: msg_param.role,
                    name: msg_param.name,
                    tool_calls: None,
                    tool_call_id: None,
                    reasoning_content: None,
                });
            }
            TaggedInputItem::ItemReference { id: _ } => {
                // Item references should be resolved before this point
                // Skip for now - they'll be handled in parse_responses_request
            }
            TaggedInputItem::FunctionCall {
                call_id,
                name,
                namespace,
                arguments,
            } => {
                // Rejoin so history matches the flattened name the model emitted
                let name = match namespace {
                    Some(ns) => format!("{ns}.{name}"),
                    None => name,
                };
                messages.push(Message {
                    audio: None,
                    content: None,
                    role: "assistant".to_string(),
                    name: None,
                    tool_calls: Some(vec![ToolCall {
                        id: Some(call_id),
                        tp: mistralrs_core::ToolType::Function,
                        function: crate::openai::FunctionCalled { name, arguments },
                    }]),
                    tool_call_id: None,
                    reasoning_content: None,
                });
            }
            TaggedInputItem::Reasoning { .. } => {}
            TaggedInputItem::FunctionCallOutput { call_id, output } => {
                // Convert to tool message
                messages.push(Message {
                    audio: None,
                    content: Some(MessageContent::from_text(output)),
                    role: "tool".to_string(),
                    name: None,
                    tool_calls: None,
                    tool_call_id: Some(call_id),
                    reasoning_content: None,
                });
            }
        }
    }

    messages
}

/// Reasoning configuration for models that support extended thinking
#[derive(Debug, Clone, Deserialize, Serialize, ToSchema)]
pub struct ReasoningConfig {
    /// Effort level for reasoning (off, low, medium, high, xhigh). "none" aliases "off"; Inkling 2 also takes "minimal".
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effort: Option<crate::responses_types::enums::ReasoningEffort>,
    /// Accepted for compatibility; currently does not change the response.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<ReasoningSummary>,
}

/// Reasoning summary configuration
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, ToSchema)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningSummary {
    /// Generate a concise summary
    Concise,
    /// Generate a detailed summary
    Detailed,
    /// Auto-select summary level
    Auto,
}

/// Text output configuration
#[derive(Debug, Clone, Deserialize, Serialize, ToSchema)]
pub struct TextConfig {
    /// Format for text output
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<TextFormat>,
}

/// Text format configuration
#[derive(Debug, Clone, Deserialize, Serialize, ToSchema)]
#[serde(tag = "type")]
pub enum TextFormat {
    /// Plain text output
    #[serde(rename = "text")]
    Text,
    /// JSON output with optional schema
    #[serde(rename = "json_schema")]
    JsonSchema {
        /// Name for the schema
        name: String,
        /// JSON Schema definition
        #[serde(skip_serializing_if = "Option::is_none")]
        schema: Option<Value>,
        /// Whether to use strict schema validation
        #[serde(skip_serializing_if = "Option::is_none")]
        strict: Option<bool>,
    },
    /// JSON object output
    #[serde(rename = "json_object")]
    JsonObject,
}

/// Stream options configuration
#[derive(Debug, Clone, Deserialize, Serialize, ToSchema)]
pub struct StreamOptions {
    /// Include usage statistics in stream
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include_usage: Option<bool>,
}

/// Request context carrying parameters to echo back in the response.
///
/// This struct captures relevant request parameters that should be
/// echoed back in the ResponseResource per the OpenResponses spec.
#[derive(Debug, Clone, Default)]
pub struct RequestContext {
    /// Tool definitions from the request
    pub tools: Option<Vec<OpenAiTool>>,
    /// Tool choice configuration from the request
    pub tool_choice: Option<mistralrs_core::ToolChoice>,
    /// Whether parallel tool calls are enabled
    pub parallel_tool_calls: Option<bool>,
    /// Text configuration from the request
    pub text: Option<TextConfig>,
    /// Temperature from the request
    pub temperature: Option<f64>,
    /// Top-p from the request
    pub top_p: Option<f64>,
    /// Presence penalty from the request
    pub presence_penalty: Option<f32>,
    /// Frequency penalty from the request
    pub frequency_penalty: Option<f32>,
    /// Top logprobs from the request
    pub top_logprobs: Option<usize>,
    /// Max output tokens from the request
    pub max_output_tokens: Option<usize>,
    /// Max tool calls from the request (even if unsupported)
    pub max_tool_calls: Option<usize>,
    /// Whether to store the response
    pub store: Option<bool>,
    /// Whether request runs in background
    pub background: Option<bool>,
}

impl RequestContext {
    /// Split a flattened `<namespace>.<name>` back into the fields Codex-style clients route on.
    fn split_tool_name(&self, called: &str) -> (String, Option<String>) {
        for tool in self.tools.iter().flatten() {
            let OpenAiTool::Namespace(namespace) = tool else {
                continue;
            };
            for entry in &namespace.tools {
                if let OpenAiNamespaceEntry::Function(f) = entry {
                    if namespace.qualified_name(&f.name) == called {
                        return (f.name.clone(), Some(namespace.name.clone()));
                    }
                }
            }
        }
        (called.to_string(), None)
    }
}

/// Include options for response content.
///
/// This enum specifies additional content to include in the response.
/// By default, certain content may be omitted for efficiency.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum IncludeOption {
    /// Include file search results (not currently supported by mistral.rs)
    #[serde(rename = "file_search_call.results")]
    FileSearchCallResults,
    /// Include message input image URLs in the response
    #[serde(rename = "message.input_image.image_url")]
    MessageInputImageUrl,
    /// Include computer call output image URLs (not currently supported by mistral.rs)
    #[serde(rename = "computer_call_output.output.image_url")]
    ComputerCallOutputImageUrl,
    /// Include reasoning encrypted content
    #[serde(rename = "reasoning.encrypted_content")]
    ReasoningEncryptedContent,
}

/// Configuration for what to include in the response
#[derive(Debug, Clone, Default)]
pub struct IncludeConfig {
    /// The raw include options from the request
    pub options: Vec<IncludeOption>,
}

impl IncludeConfig {
    /// Create a new IncludeConfig from the request options
    pub fn new(options: Option<Vec<IncludeOption>>) -> Self {
        Self {
            options: options.unwrap_or_default(),
        }
    }

    /// Check if a specific option is included
    pub fn has(&self, option: &IncludeOption) -> bool {
        self.options.contains(option)
    }

    /// Check if reasoning content should be included
    pub fn include_reasoning(&self) -> bool {
        // Reasoning is included by default unless explicitly filtered
        // The ReasoningEncryptedContent option is for encrypted reasoning,
        // which we don't support - regular reasoning is always included
        true
    }
}

/// OpenResponses API create request
#[derive(Debug, Clone, Deserialize, Serialize, ToSchema)]
pub struct OpenResponsesCreateRequest {
    // ===== Core OpenResponses Fields =====
    /// The model to use for this request
    #[serde(default = "default_model")]
    pub model: String,

    /// Adapter alias or exact generation to activate for this request.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter: Option<AdapterSelection>,

    /// The input for the response - can be a string or array of input items
    pub input: OpenResponsesInput,

    /// Additional instructions that guide the model's behavior
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,

    /// ID of a previous response for multi-turn conversations
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_response_id: Option<String>,

    /// Whether to stream the response using server-sent events
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,

    /// Stream options for controlling streaming behavior
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<StreamOptions>,

    /// Whether to run the request in background (async)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub background: Option<bool>,

    /// Whether to store the response for later retrieval
    #[serde(skip_serializing_if = "Option::is_none")]
    pub store: Option<bool>,

    /// User-provided metadata (up to 16 key-value pairs)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,

    /// Specifies additional content to include in the response
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include: Option<Vec<IncludeOption>>,

    // ===== Generation Parameters =====
    /// Maximum number of output tokens to generate
    #[serde(
        alias = "max_tokens",
        alias = "max_completion_tokens",
        skip_serializing_if = "Option::is_none"
    )]
    pub max_output_tokens: Option<usize>,

    /// Temperature for sampling (0-2)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,

    /// Top-p (nucleus) sampling parameter (0-1)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,

    /// Continue generation past EOS until another stop condition is met
    #[serde(default)]
    pub ignore_eos: bool,

    /// Seed for deterministic request-scoped sampling
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,

    /// Presence penalty (-2.0 to 2.0)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,

    /// Frequency penalty (-2.0 to 2.0)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f32>,

    /// Number of top log probabilities to return
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_logprobs: Option<usize>,

    // ===== Tool Calling =====
    /// Tool definitions available for the model to call
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<OpenAiTool>>,

    /// Controls how the model uses tools
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<mistralrs_core::ToolChoice>,

    /// Whether to allow parallel tool calls.
    ///
    /// NOTE: Only `true` (default) or `None` is supported. Setting this to `false`
    /// will return an error as mistral.rs does not support disabling parallel tool calls.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,

    /// Maximum number of tool calls allowed.
    ///
    /// NOTE: This parameter is not supported. Setting any value will return an error
    /// as mistral.rs does not support limiting the number of tool calls.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tool_calls: Option<usize>,

    /// Maximum number of agentic tool rounds (mistral.rs extension)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tool_rounds: Option<usize>,

    /// Required output files to surface from tool calls (mistral.rs extension)
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schema(value_type = Option<Vec<serde_json::Value>>)]
    pub files: Option<Vec<mistralrs_core::RequestedFile>>,

    // ===== Reasoning =====
    /// Configuration for reasoning/thinking behavior
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<ReasoningConfig>,

    /// Maximum reasoning tokens before generation switches to the answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_max_tokens: Option<usize>,

    // ===== Output Format =====
    /// Text output configuration
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<TextConfig>,

    /// Truncation strategy when input exceeds context window
    #[serde(skip_serializing_if = "Option::is_none")]
    pub truncation: Option<crate::responses_types::enums::TruncationStrategy>,

    // ===== mistral.rs Extensions (non-standard) =====
    /// Stop sequences to end generation
    #[serde(rename = "stop", skip_serializing_if = "Option::is_none")]
    pub stop_seqs: Option<crate::openai::StopTokens>,

    /// Response format (legacy, prefer `text` field)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<crate::openai::ResponseFormat>,

    /// Logit bias for token manipulation
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logit_bias: Option<HashMap<u32, f32>>,

    /// Whether to return log probabilities
    #[serde(default)]
    pub logprobs: bool,

    /// Number of completions to generate
    #[serde(rename = "n", default = "default_1usize")]
    pub n_choices: usize,

    /// Repetition penalty (mistral.rs extension)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repetition_penalty: Option<f32>,

    /// Top-k sampling (mistral.rs extension)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,

    /// Grammar for constrained generation (mistral.rs extension)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grammar: Option<crate::openai::Grammar>,

    /// Min-p sampling (mistral.rs extension)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f64>,

    /// DRY multiplier (mistral.rs extension)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dry_multiplier: Option<f32>,

    /// DRY base (mistral.rs extension)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dry_base: Option<f32>,

    /// DRY allowed length (mistral.rs extension)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dry_allowed_length: Option<usize>,

    /// DRY sequence breakers (mistral.rs extension)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dry_sequence_breakers: Option<Vec<String>>,
}

fn default_model() -> String {
    "default".to_string()
}

fn default_1usize() -> usize {
    1
}

/// OpenResponses streaming event format
#[derive(Debug, Clone, Serialize, ToSchema)]
#[serde(tag = "type")]
pub enum OpenResponsesStreamEvent {
    /// Response created event
    #[serde(rename = "response.created")]
    ResponseCreated {
        sequence_number: u64,
        response: ResponseResource,
    },
    /// Response in progress event
    #[serde(rename = "response.in_progress")]
    ResponseInProgress {
        sequence_number: u64,
        response: ResponseResource,
    },
    /// Output item added event
    #[serde(rename = "response.output_item.added")]
    OutputItemAdded {
        sequence_number: u64,
        output_index: usize,
        item: OutputItem,
    },
    /// Content part added event
    #[serde(rename = "response.content_part.added")]
    ContentPartAdded {
        sequence_number: u64,
        output_index: usize,
        content_index: usize,
        part: OutputContent,
    },
    /// Text delta event
    #[serde(rename = "response.output_text.delta")]
    OutputTextDelta {
        sequence_number: u64,
        output_index: usize,
        content_index: usize,
        delta: String,
    },
    /// Content part done event
    #[serde(rename = "response.content_part.done")]
    ContentPartDone {
        sequence_number: u64,
        output_index: usize,
        content_index: usize,
        part: OutputContent,
    },
    /// Output item done event
    #[serde(rename = "response.output_item.done")]
    OutputItemDone {
        sequence_number: u64,
        output_index: usize,
        item: OutputItem,
    },
    /// Function call arguments delta
    #[serde(rename = "response.function_call_arguments.delta")]
    FunctionCallArgumentsDelta {
        sequence_number: u64,
        output_index: usize,
        call_id: String,
        delta: String,
    },
    /// Function call arguments done
    #[serde(rename = "response.function_call_arguments.done")]
    FunctionCallArgumentsDone {
        sequence_number: u64,
        output_index: usize,
        call_id: String,
        arguments: String,
    },
    /// Reasoning text delta
    #[serde(rename = "response.reasoning_text.delta")]
    ReasoningTextDelta {
        sequence_number: u64,
        item_id: String,
        output_index: usize,
        content_index: usize,
        delta: String,
    },
    /// Reasoning text done
    #[serde(rename = "response.reasoning_text.done")]
    ReasoningTextDone {
        sequence_number: u64,
        item_id: String,
        output_index: usize,
        content_index: usize,
        text: String,
    },
    /// Response completed event
    #[serde(rename = "response.completed")]
    ResponseCompleted {
        sequence_number: u64,
        response: ResponseResource,
    },
    /// Response failed event
    #[serde(rename = "response.failed")]
    ResponseFailed {
        sequence_number: u64,
        response: ResponseResource,
    },
    /// Response incomplete event
    #[serde(rename = "response.incomplete")]
    ResponseIncomplete {
        sequence_number: u64,
        response: ResponseResource,
    },
    /// Error event
    #[serde(rename = "error")]
    Error {
        sequence_number: u64,
        code: String,
        message: String,
        param: Option<String>,
    },
}

fn api_error_code(error: &ApiError) -> String {
    error.code.clone().unwrap_or_else(|| match error.kind {
        ApiErrorKind::InvalidRequest => "invalid_request".to_string(),
        ApiErrorKind::NotFound => "not_found".to_string(),
        ApiErrorKind::Conflict => "conflict".to_string(),
        ApiErrorKind::PayloadTooLarge => "request_body_too_large".to_string(),
        ApiErrorKind::UnsupportedMediaType => "invalid_content_type".to_string(),
        ApiErrorKind::RateLimited => "rate_limit_exceeded".to_string(),
        ApiErrorKind::Unavailable | ApiErrorKind::Overloaded => "service_unavailable".to_string(),
        ApiErrorKind::Internal => "internal_error".to_string(),
    })
}

fn response_error_from_api_error(error: ApiError) -> ResponseError {
    let code = api_error_code(&error);
    ResponseError::new(code, error.message)
}

fn unsupported_background_stream_error() -> ApiError {
    ApiError::new(
        ApiErrorKind::InvalidRequest,
        "`background: true` with `stream: true` is not supported by this server.",
        Some("unsupported_parameter_combination"),
        Some("background,stream"),
    )
}

fn stream_error_from_api_error(sequence_number: u64, error: ApiError) -> OpenResponsesStreamEvent {
    OpenResponsesStreamEvent::Error {
        sequence_number,
        code: api_error_code(&error),
        message: error.message,
        param: error.param,
    }
}

fn classify_api_error(
    state: &SharedMistralRsState,
    error: &(dyn std::error::Error + 'static),
    fallback: ApiErrorKind,
) -> ApiError {
    let api_error = ApiError::from_error(error, fallback);
    if matches!(
        api_error.kind,
        ApiErrorKind::Internal | ApiErrorKind::Unavailable | ApiErrorKind::Overloaded
    ) {
        MistralRs::maybe_log_error(state.clone(), error);
    }
    api_error
}

#[derive(Clone)]
struct PendingShellCall {
    call_id: String,
    commands: Vec<String>,
}

type PendingShellCalls = HashMap<(usize, String), PendingShellCall>;

#[derive(Clone)]
struct MessageOutputItemState {
    id: String,
}

impl MessageOutputItemState {
    fn new() -> Self {
        Self {
            id: format!("msg_{}", Uuid::new_v4()),
        }
    }

    fn added_item(&self) -> OutputItem {
        OutputItem::message(self.id.clone(), vec![], ItemStatus::InProgress)
    }

    fn item_with_text(
        &self,
        text: String,
        response_id: &str,
        files: &[mistralrs_core::File],
        status: ItemStatus,
    ) -> OutputItem {
        OutputItem::message(
            self.id.clone(),
            vec![output_text_with_file_annotations(text, response_id, files)],
            status,
        )
    }
}

fn shell_output_parts(data: &AgenticToolCallData) -> Option<Vec<ShellCallOutputPart>> {
    let AgenticToolCallData::Shell {
        stdout,
        stderr,
        exit_code,
        status,
        timed_out,
        ..
    } = data
    else {
        return None;
    };

    let mut parts = Vec::new();
    if let Some(stdout) = stdout.as_ref().filter(|s| !s.is_empty()) {
        parts.push(ShellCallOutputPart::Stdout {
            text: stdout.clone(),
        });
    }
    if let Some(stderr) = stderr.as_ref().filter(|s| !s.is_empty()) {
        parts.push(ShellCallOutputPart::Stderr {
            text: stderr.clone(),
        });
    }
    parts.push(ShellCallOutputPart::Outcome {
        status: status.clone().unwrap_or_else(|| "completed".to_string()),
        exit_code: *exit_code,
        timed_out: *timed_out,
    });
    Some(parts)
}

fn record_shell_progress_items(
    pending: &mut PendingShellCalls,
    output_items: &mut Vec<OutputItem>,
    round: usize,
    tool_name: &str,
    phase: &AgenticToolCallPhase,
) -> Option<Vec<OutputItem>> {
    match phase {
        AgenticToolCallPhase::Calling(AgenticToolCallData::Shell { commands, .. }) => {
            let call_id = format!("call_{}", Uuid::new_v4().simple());
            let item = OutputItem::shell_call(
                format!("sc_{}", Uuid::new_v4().simple()),
                call_id.clone(),
                commands.clone(),
                ItemStatus::Completed,
            );
            pending.insert(
                (round, tool_name.to_string()),
                PendingShellCall {
                    call_id,
                    commands: commands.clone(),
                },
            );
            output_items.push(item.clone());
            Some(vec![item])
        }
        AgenticToolCallPhase::Complete(data @ AgenticToolCallData::Shell { commands, .. }) => {
            let key = (round, tool_name.to_string());
            let pending_call = pending.remove(&key).unwrap_or_else(|| PendingShellCall {
                call_id: format!("call_{}", Uuid::new_v4().simple()),
                commands: commands.clone(),
            });
            let mut items = Vec::new();
            if !output_items.iter().any(|item| match item {
                OutputItem::ShellCall { call_id, .. } => call_id == &pending_call.call_id,
                _ => false,
            }) {
                let call_item = OutputItem::shell_call(
                    format!("sc_{}", Uuid::new_v4().simple()),
                    pending_call.call_id.clone(),
                    pending_call.commands.clone(),
                    ItemStatus::Completed,
                );
                output_items.push(call_item.clone());
                items.push(call_item);
            }
            let output_item = OutputItem::shell_call_output(
                format!("sco_{}", Uuid::new_v4().simple()),
                pending_call.call_id,
                shell_output_parts(data).unwrap_or_default(),
                ItemStatus::Completed,
            );
            output_items.push(output_item.clone());
            items.push(output_item);
            Some(items)
        }
        _ => None,
    }
}

/// OpenResponses streamer that emits proper event types
pub struct OpenResponsesStreamer {
    /// Receiver for responses from the core
    rx: Receiver<Response>,
    /// Done state
    done_state: DoneState,
    /// Shared state
    state: SharedMistralRsState,
    /// Streaming state for tracking events
    streaming_state: StreamingState,
    /// Metadata from the request
    metadata: Option<Value>,
    /// Pending events to emit
    pending_events: Vec<OpenResponsesStreamEvent>,
    /// Accumulated text for the current output
    accumulated_text: String,
    /// Accumulated reasoning for the current output
    accumulated_reasoning: String,
    /// Whether content part has been added
    content_part_added: bool,
    /// Whether output item has been added
    output_item_added: bool,
    reasoning_item_id: String,
    reasoning_item_added: bool,
    reasoning_item_done: bool,
    /// Store flag
    store: bool,
    /// Conversation history for storage
    conversation_history: Option<Vec<Message>>,
    /// Callback when done
    on_done: Option<OnDoneCallback<OpenResponsesStreamEvent>>,
    /// Collected events for storage
    events: Vec<OpenResponsesStreamEvent>,
    /// Request context for echoing back request parameters
    request_context: RequestContext,
    message_output_item: MessageOutputItemState,
    shell_output_items: Vec<OutputItem>,
    function_call_items: Vec<OutputItem>,
    pending_shell_calls: PendingShellCalls,
    files: Vec<mistralrs_core::File>,
    outcome: Option<StreamOutcomeHandle>,
}

impl OpenResponsesStreamer {
    /// Create a new OpenResponses streamer
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        rx: Receiver<Response>,
        state: SharedMistralRsState,
        response_id: String,
        model: String,
        metadata: Option<Value>,
        store: bool,
        conversation_history: Option<Vec<Message>>,
        request_context: RequestContext,
        outcome: Option<StreamOutcomeHandle>,
    ) -> Self {
        let created_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();

        Self {
            rx,
            done_state: DoneState::Running,
            state,
            streaming_state: StreamingState::new(response_id, model, created_at),
            metadata,
            pending_events: Vec::new(),
            accumulated_text: String::new(),
            accumulated_reasoning: String::new(),
            content_part_added: false,
            output_item_added: false,
            reasoning_item_id: format!("rs_{}", Uuid::new_v4()),
            reasoning_item_added: false,
            reasoning_item_done: false,
            store,
            conversation_history,
            on_done: None,
            events: Vec::new(),
            request_context,
            message_output_item: MessageOutputItemState::new(),
            shell_output_items: Vec::new(),
            function_call_items: Vec::new(),
            pending_shell_calls: HashMap::new(),
            files: Vec::new(),
            outcome,
        }
    }

    fn reasoning_output_index(&self) -> usize {
        self.shell_output_items.len()
    }

    fn message_output_index(&self) -> usize {
        self.shell_output_items.len() + usize::from(self.reasoning_item_added)
    }

    fn finish_reasoning_item(&mut self, events: &mut Vec<OpenResponsesStreamEvent>) {
        if !self.reasoning_item_added || self.reasoning_item_done {
            return;
        }
        self.reasoning_item_done = true;
        let output_index = self.reasoning_output_index();
        let seq = self.streaming_state.next_sequence_number();
        events.push(OpenResponsesStreamEvent::ReasoningTextDone {
            sequence_number: seq,
            item_id: self.reasoning_item_id.clone(),
            output_index,
            content_index: 0,
            text: self.accumulated_reasoning.clone(),
        });
        let seq = self.streaming_state.next_sequence_number();
        events.push(OpenResponsesStreamEvent::OutputItemDone {
            sequence_number: seq,
            output_index,
            item: OutputItem::reasoning(
                self.reasoning_item_id.clone(),
                self.accumulated_reasoning.clone(),
                ItemStatus::Completed,
            ),
        });
    }

    /// Build initial response resource
    fn build_response_resource(&self, status: ResponseStatus) -> ResponseResource {
        let mut resource = ResponseResource::new(
            self.streaming_state.response_id.clone(),
            self.streaming_state.model.clone(),
            self.streaming_state.created_at,
        );
        resource.status = status;
        resource.metadata = self.metadata.clone();

        // Populate request parameters from context
        resource.tools = self.request_context.tools.clone();
        resource.tool_choice = self.request_context.tool_choice.clone();
        resource.parallel_tool_calls = self.request_context.parallel_tool_calls;
        resource.text = self.request_context.text.clone();
        resource.temperature = self.request_context.temperature;
        resource.top_p = self.request_context.top_p;
        resource.presence_penalty = self.request_context.presence_penalty;
        resource.frequency_penalty = self.request_context.frequency_penalty;
        resource.top_logprobs = self.request_context.top_logprobs;
        resource.max_output_tokens = self.request_context.max_output_tokens;
        resource.max_tool_calls = self.request_context.max_tool_calls;
        resource.store = self.request_context.store;
        resource.background = self.request_context.background;

        resource
    }

    /// Build current response resource with output
    fn build_current_response(&self, status: ResponseStatus) -> ResponseResource {
        let mut resource = self.build_response_resource(status);
        resource.output.extend(self.shell_output_items.clone());
        if self.reasoning_item_added {
            resource.output.push(OutputItem::reasoning(
                self.reasoning_item_id.clone(),
                self.accumulated_reasoning.clone(),
                if self.reasoning_item_done {
                    ItemStatus::Completed
                } else {
                    ItemStatus::InProgress
                },
            ));
        }
        resource.output.extend(self.function_call_items.clone());

        // Build output items from accumulated state
        if !self.accumulated_text.is_empty() {
            let item = self.message_output_item.item_with_text(
                self.accumulated_text.clone(),
                &self.streaming_state.response_id,
                &self.files,
                match status {
                    ResponseStatus::Completed => ItemStatus::Completed,
                    ResponseStatus::Incomplete => ItemStatus::Incomplete,
                    _ => ItemStatus::InProgress,
                },
            );
            resource.output.push(item);
            resource.output_text = Some(self.accumulated_text.clone());
        }

        // Include reasoning if available
        if !self.accumulated_reasoning.is_empty() {
            resource.reasoning = Some(self.accumulated_reasoning.clone());
        }

        resource
    }
}

impl futures::Stream for OpenResponsesStreamer {
    type Item = Result<Event, axum::Error>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        // Check for pending events first
        if !self.pending_events.is_empty() {
            let event = self.pending_events.remove(0);
            self.events.push(event.clone());
            return Poll::Ready(Some(
                Event::default()
                    .event(get_event_type(&event))
                    .json_data(event),
            ));
        }

        match self.done_state {
            DoneState::SendingDone => {
                self.done_state = DoneState::Done;
                return Poll::Ready(Some(Ok(Event::default().data("[DONE]"))));
            }
            DoneState::Done => {
                // Store conversation history if needed
                if self.store {
                    if let Some(history) = self.conversation_history.take() {
                        let cache = get_response_cache();
                        let mut history = history;

                        // Add assistant's response
                        if !self.accumulated_text.is_empty() {
                            history.push(Message {
                                audio: None,
                                content: Some(MessageContent::from_text(
                                    self.accumulated_text.clone(),
                                )),
                                role: "assistant".to_string(),
                                name: None,
                                tool_calls: None,
                                tool_call_id: None,
                                reasoning_content: (!self.accumulated_reasoning.is_empty())
                                    .then(|| self.accumulated_reasoning.clone()),
                            });
                        }

                        let _ = cache.store_conversation_history(
                            self.streaming_state.response_id.clone(),
                            history,
                        );
                    }
                }

                if let Some(on_done) = &self.on_done {
                    on_done(&self.events);
                }
                return Poll::Ready(None);
            }
            DoneState::Running => (),
        }

        // Emit response.created if not sent
        if !self.streaming_state.created_sent {
            self.streaming_state.created_sent = true;
            let seq = self.streaming_state.next_sequence_number();
            let response = self.build_response_resource(ResponseStatus::Queued);
            let event = OpenResponsesStreamEvent::ResponseCreated {
                sequence_number: seq,
                response,
            };
            self.events.push(event.clone());
            return Poll::Ready(Some(
                Event::default().event("response.created").json_data(event),
            ));
        }

        match self.rx.poll_recv(cx) {
            Poll::Ready(Some(resp)) => {
                observe_response(&self.outcome, &resp);
                match resp {
                    Response::ModelError(msg, _) => {
                        MistralRs::maybe_log_error(
                            self.state.clone(),
                            &ModelErrorMessage(msg.to_string()),
                        );

                        let seq = self.streaming_state.next_sequence_number();
                        let mut response = self.build_current_response(ResponseStatus::Failed);
                        response.error =
                            Some(response_error_from_api_error(ApiError::model_error()));

                        let event = OpenResponsesStreamEvent::ResponseFailed {
                            sequence_number: seq,
                            response,
                        };

                        self.done_state = DoneState::SendingDone;
                        self.events.push(event.clone());
                        Poll::Ready(Some(
                            Event::default().event("response.failed").json_data(event),
                        ))
                    }
                    Response::ValidationError(e) => {
                        let seq = self.streaming_state.next_sequence_number();
                        let error = classify_api_error(
                            &self.state,
                            e.as_ref(),
                            ApiErrorKind::InvalidRequest,
                        );
                        self.done_state = DoneState::SendingDone;
                        // Codex only treats a failed response, not a stream `error`, as context overflow.
                        if error.code.as_deref() == Some(CONTEXT_LENGTH_EXCEEDED_CODE) {
                            let mut response = self.build_current_response(ResponseStatus::Failed);
                            response.error = Some(response_error_from_api_error(error));
                            let event = OpenResponsesStreamEvent::ResponseFailed {
                                sequence_number: seq,
                                response,
                            };
                            self.events.push(event.clone());
                            return Poll::Ready(Some(
                                Event::default().event("response.failed").json_data(event),
                            ));
                        }
                        let event = stream_error_from_api_error(seq, error);
                        self.events.push(event.clone());
                        Poll::Ready(Some(Event::default().event("error").json_data(event)))
                    }
                    Response::InternalError(e) => {
                        let seq = self.streaming_state.next_sequence_number();
                        let error =
                            classify_api_error(&self.state, e.as_ref(), ApiErrorKind::Internal);
                        let event = stream_error_from_api_error(seq, error);
                        self.done_state = DoneState::SendingDone;
                        self.events.push(event.clone());
                        Poll::Ready(Some(Event::default().event("error").json_data(event)))
                    }
                    Response::Chunk(chat_chunk) => {
                        let mut events_to_emit = Vec::new();

                        // Emit response.in_progress if not sent
                        if !self.streaming_state.in_progress_sent {
                            self.streaming_state.in_progress_sent = true;
                            let seq = self.streaming_state.next_sequence_number();
                            let response = self.build_response_resource(ResponseStatus::InProgress);
                            events_to_emit.push(OpenResponsesStreamEvent::ResponseInProgress {
                                sequence_number: seq,
                                response,
                            });
                        }

                        // Check if all choices are finished
                        let all_finished =
                            chat_chunk.choices.iter().all(|c| c.finish_reason.is_some());

                        for choice in &chat_chunk.choices {
                            if let Some(reasoning) = &choice.delta.reasoning_content {
                                let output_index = self.reasoning_output_index();
                                if !self.reasoning_item_added {
                                    self.reasoning_item_added = true;
                                    let seq = self.streaming_state.next_sequence_number();
                                    events_to_emit.push(
                                        OpenResponsesStreamEvent::OutputItemAdded {
                                            sequence_number: seq,
                                            output_index,
                                            item: OutputItem::reasoning(
                                                self.reasoning_item_id.clone(),
                                                String::new(),
                                                ItemStatus::InProgress,
                                            ),
                                        },
                                    );
                                }
                                self.accumulated_reasoning.push_str(reasoning);
                                let seq = self.streaming_state.next_sequence_number();
                                events_to_emit.push(OpenResponsesStreamEvent::ReasoningTextDelta {
                                    sequence_number: seq,
                                    item_id: self.reasoning_item_id.clone(),
                                    output_index,
                                    content_index: 0,
                                    delta: reasoning.clone(),
                                });
                            }

                            if choice.delta.content.is_some() || choice.delta.tool_calls.is_some() {
                                self.finish_reasoning_item(&mut events_to_emit);
                            }
                            let message_output_index = self.message_output_index();

                            // Handle text content
                            if let Some(content) = &choice.delta.content {
                                // Emit output_item.added if not done
                                if !self.output_item_added {
                                    self.output_item_added = true;
                                    let seq = self.streaming_state.next_sequence_number();
                                    let item = self.message_output_item.added_item();
                                    events_to_emit.push(
                                        OpenResponsesStreamEvent::OutputItemAdded {
                                            sequence_number: seq,
                                            output_index: message_output_index,
                                            item,
                                        },
                                    );
                                }

                                // Emit content_part.added if not done
                                if !self.content_part_added {
                                    self.content_part_added = true;
                                    let seq = self.streaming_state.next_sequence_number();
                                    let part = OutputContent::text(String::new());
                                    events_to_emit.push(
                                        OpenResponsesStreamEvent::ContentPartAdded {
                                            sequence_number: seq,
                                            output_index: message_output_index,
                                            content_index: 0,
                                            part,
                                        },
                                    );
                                }

                                // Accumulate text
                                self.accumulated_text.push_str(content);

                                // Emit text delta
                                let seq = self.streaming_state.next_sequence_number();
                                events_to_emit.push(OpenResponsesStreamEvent::OutputTextDelta {
                                    sequence_number: seq,
                                    output_index: message_output_index,
                                    content_index: 0,
                                    delta: content.clone(),
                                });
                            }

                            // Tool calls arrive fully parsed, so each one is a complete output item
                            if let Some(tool_calls) = &choice.delta.tool_calls {
                                for tool_call in tool_calls {
                                    let output_index =
                                        message_output_index + 1 + self.function_call_items.len();
                                    let (name, namespace) = self
                                        .request_context
                                        .split_tool_name(&tool_call.function.name);
                                    let item = OutputItem::function_call(
                                        format!("fc_{}", Uuid::new_v4()),
                                        tool_call.id.clone(),
                                        name,
                                        namespace,
                                        tool_call.function.arguments.clone(),
                                        ItemStatus::Completed,
                                    );
                                    let seq = self.streaming_state.next_sequence_number();
                                    events_to_emit.push(
                                        OpenResponsesStreamEvent::OutputItemAdded {
                                            sequence_number: seq,
                                            output_index,
                                            item: item.clone(),
                                        },
                                    );
                                    let seq = self.streaming_state.next_sequence_number();
                                    events_to_emit.push(
                                        OpenResponsesStreamEvent::FunctionCallArgumentsDelta {
                                            sequence_number: seq,
                                            output_index,
                                            call_id: tool_call.id.clone(),
                                            delta: tool_call.function.arguments.clone(),
                                        },
                                    );
                                    let seq = self.streaming_state.next_sequence_number();
                                    events_to_emit.push(
                                        OpenResponsesStreamEvent::FunctionCallArgumentsDone {
                                            sequence_number: seq,
                                            output_index,
                                            call_id: tool_call.id.clone(),
                                            arguments: tool_call.function.arguments.clone(),
                                        },
                                    );
                                    let seq = self.streaming_state.next_sequence_number();
                                    events_to_emit.push(OpenResponsesStreamEvent::OutputItemDone {
                                        sequence_number: seq,
                                        output_index,
                                        item: item.clone(),
                                    });
                                    self.function_call_items.push(item);
                                }
                            }
                        }

                        // If all finished, emit completion events
                        if all_finished {
                            let incomplete_details = incomplete_details_for_finish(
                                chat_chunk
                                    .choices
                                    .iter()
                                    .filter_map(|choice| choice.finish_reason.as_deref()),
                            );
                            let (status, item_status) = if incomplete_details.is_some() {
                                (ResponseStatus::Incomplete, ItemStatus::Incomplete)
                            } else {
                                (ResponseStatus::Completed, ItemStatus::Completed)
                            };
                            self.finish_reasoning_item(&mut events_to_emit);
                            let message_output_index = self.message_output_index();
                            // Emit content_part.done
                            if self.content_part_added {
                                let seq = self.streaming_state.next_sequence_number();
                                let part = output_text_with_file_annotations(
                                    self.accumulated_text.clone(),
                                    &self.streaming_state.response_id,
                                    &self.files,
                                );
                                events_to_emit.push(OpenResponsesStreamEvent::ContentPartDone {
                                    sequence_number: seq,
                                    output_index: message_output_index,
                                    content_index: 0,
                                    part,
                                });
                            }

                            // Emit output_item.done
                            if self.output_item_added {
                                let seq = self.streaming_state.next_sequence_number();
                                let item = self.message_output_item.item_with_text(
                                    self.accumulated_text.clone(),
                                    &self.streaming_state.response_id,
                                    &self.files,
                                    item_status,
                                );
                                events_to_emit.push(OpenResponsesStreamEvent::OutputItemDone {
                                    sequence_number: seq,
                                    output_index: message_output_index,
                                    item,
                                });
                            }

                            // Emit response.completed, or response.incomplete when the output was cut
                            let seq = self.streaming_state.next_sequence_number();
                            let mut response = self.build_current_response(status);
                            response.incomplete_details = incomplete_details;
                            response.adapter_generation = chat_chunk.adapter_generation.clone();
                            response.completed_at = Some(
                                SystemTime::now()
                                    .duration_since(UNIX_EPOCH)
                                    .unwrap()
                                    .as_secs(),
                            );

                            // Add usage from chunk if available
                            if let Some(usage) = &chat_chunk.usage {
                                response.usage = Some(ResponseUsage::from(usage));
                            }

                            events_to_emit.push(terminal_event(seq, response));

                            self.done_state = DoneState::SendingDone;
                        }

                        MistralRs::maybe_log_response(self.state.clone(), &chat_chunk);

                        // Return first event, queue the rest
                        if !events_to_emit.is_empty() {
                            let first_event = events_to_emit.remove(0);
                            self.pending_events.extend(events_to_emit);
                            self.events.push(first_event.clone());
                            Poll::Ready(Some(
                                Event::default()
                                    .event(get_event_type(&first_event))
                                    .json_data(first_event),
                            ))
                        } else {
                            // Chunk consumed without producing an event; re-poll immediately
                            cx.waker().wake_by_ref();
                            Poll::Pending
                        }
                    }
                    Response::Done(chat_resp) => {
                        // Handle non-streaming completion through chunk path
                        // This shouldn't normally happen in streaming mode
                        let seq = self.streaming_state.next_sequence_number();
                        let response = chat_response_to_response_resource(
                            &chat_resp,
                            self.streaming_state.response_id.clone(),
                            self.streaming_state.model.clone(),
                            self.metadata.clone(),
                            &self.request_context,
                            &self.shell_output_items,
                            &self.files,
                        );
                        let event = terminal_event(seq, response);
                        self.done_state = DoneState::SendingDone;
                        self.events.push(event.clone());
                        Poll::Ready(Some(
                            Event::default()
                                .event(get_event_type(&event))
                                .json_data(event),
                        ))
                    }
                    Response::AgenticToolCallProgress {
                        round,
                        tool_name,
                        phase,
                    } => {
                        let mut pending_shell_calls = std::mem::take(&mut self.pending_shell_calls);
                        let mut shell_output_items = std::mem::take(&mut self.shell_output_items);
                        let shell_items = record_shell_progress_items(
                            &mut pending_shell_calls,
                            &mut shell_output_items,
                            round,
                            &tool_name,
                            &phase,
                        );
                        self.pending_shell_calls = pending_shell_calls;
                        self.shell_output_items = shell_output_items;
                        if let Some(items) = shell_items {
                            let base_index =
                                self.shell_output_items.len().saturating_sub(items.len());
                            let mut events = Vec::new();
                            for (idx, item) in items.into_iter().enumerate() {
                                let output_index = base_index + idx;
                                let seq = self.streaming_state.next_sequence_number();
                                events.push(OpenResponsesStreamEvent::OutputItemAdded {
                                    sequence_number: seq,
                                    output_index,
                                    item: item.clone(),
                                });
                                let seq = self.streaming_state.next_sequence_number();
                                events.push(OpenResponsesStreamEvent::OutputItemDone {
                                    sequence_number: seq,
                                    output_index,
                                    item,
                                });
                            }
                            let first = events.remove(0);
                            self.pending_events.extend(events);
                            self.events.push(first.clone());
                            Poll::Ready(Some(
                                Event::default()
                                    .event(get_event_type(&first))
                                    .json_data(first),
                            ))
                        } else {
                            Poll::Ready(Some(
                                Event::default()
                                    .event("agentic_tool_call_progress")
                                    .json_data(crate::chat_completion::serialize_agentic_progress(
                                        round, &tool_name, &phase,
                                    )),
                            ))
                        }
                    }
                    Response::File(file) => {
                        self.files.push(file.clone());
                        Poll::Ready(Some(
                            Event::default().event("file_produced").json_data(file),
                        ))
                    }
                    _ => {
                        cx.waker().wake_by_ref();
                        Poll::Pending
                    }
                }
            }
            Poll::Ready(None) => {
                let channel_error = anyhow::anyhow!("Response channel closed before completion.");
                let api_error =
                    classify_api_error(&self.state, channel_error.as_ref(), ApiErrorKind::Internal);
                let seq = self.streaming_state.next_sequence_number();
                let event = stream_error_from_api_error(seq, api_error);
                self.done_state = DoneState::SendingDone;
                self.events.push(event.clone());
                Poll::Ready(Some(Event::default().event("error").json_data(event)))
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

/// Get the event type string for an event
fn get_event_type(event: &OpenResponsesStreamEvent) -> &'static str {
    match event {
        OpenResponsesStreamEvent::ResponseCreated { .. } => "response.created",
        OpenResponsesStreamEvent::ResponseInProgress { .. } => "response.in_progress",
        OpenResponsesStreamEvent::OutputItemAdded { .. } => "response.output_item.added",
        OpenResponsesStreamEvent::ContentPartAdded { .. } => "response.content_part.added",
        OpenResponsesStreamEvent::OutputTextDelta { .. } => "response.output_text.delta",
        OpenResponsesStreamEvent::ContentPartDone { .. } => "response.content_part.done",
        OpenResponsesStreamEvent::OutputItemDone { .. } => "response.output_item.done",
        OpenResponsesStreamEvent::FunctionCallArgumentsDelta { .. } => {
            "response.function_call_arguments.delta"
        }
        OpenResponsesStreamEvent::FunctionCallArgumentsDone { .. } => {
            "response.function_call_arguments.done"
        }
        OpenResponsesStreamEvent::ReasoningTextDelta { .. } => "response.reasoning_text.delta",
        OpenResponsesStreamEvent::ReasoningTextDone { .. } => "response.reasoning_text.done",
        OpenResponsesStreamEvent::ResponseCompleted { .. } => "response.completed",
        OpenResponsesStreamEvent::ResponseFailed { .. } => "response.failed",
        OpenResponsesStreamEvent::ResponseIncomplete { .. } => "response.incomplete",
        OpenResponsesStreamEvent::Error { .. } => "error",
    }
}

/// Response responder types for OpenResponses API
pub type OpenResponsesResponder =
    BaseCompletionResponder<ResponseResource, KeepAliveStream<OpenResponsesStreamer>>;

impl IntoResponse for OpenResponsesResponder {
    fn into_response(self) -> axum::response::Response {
        match self {
            OpenResponsesResponder::Sse(s) => s.into_response(),
            OpenResponsesResponder::Json(s) => Json(s).into_response(),
            OpenResponsesResponder::InternalError(e) => {
                openai_error_from_error(e.as_ref(), ApiErrorKind::Internal)
            }
            OpenResponsesResponder::ValidationError(e) => {
                openai_error_from_error(e.as_ref(), ApiErrorKind::InvalidRequest)
            }
            OpenResponsesResponder::ModelError(_, _) => {
                openai_error_response(ApiError::model_error())
            }
        }
    }
}

fn response_container_id(response_id: &str) -> String {
    let sanitized: String = response_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    format!("cntr_{sanitized}")
}

fn container_file_annotations(
    response_id: &str,
    files: &[mistralrs_core::File],
) -> Vec<Annotation> {
    let container_id = response_container_id(response_id);
    files
        .iter()
        .filter(|file| !file.content.is_error())
        .map(|file| Annotation::ContainerFileCitation {
            file_id: file.id.clone(),
            index: None,
            container_id: container_id.clone(),
            end_index: 0,
            filename: file.name.clone(),
            start_index: 0,
        })
        .collect()
}

fn output_text_with_file_annotations(
    text: String,
    response_id: &str,
    files: &[mistralrs_core::File],
) -> OutputContent {
    let annotations = container_file_annotations(response_id, files);
    if annotations.is_empty() {
        OutputContent::text(text)
    } else {
        OutputContent::text_with_annotations(text, annotations)
    }
}

/// The Responses API reports a `length` finish as `incomplete` with reason `max_output_tokens`.
fn incomplete_details_for_finish<'a>(
    mut finish_reasons: impl Iterator<Item = &'a str>,
) -> Option<IncompleteDetails> {
    finish_reasons
        .any(|reason| reason == "length")
        .then(IncompleteDetails::max_output_tokens)
}

fn terminal_event(sequence_number: u64, response: ResponseResource) -> OpenResponsesStreamEvent {
    if response.status == ResponseStatus::Incomplete {
        OpenResponsesStreamEvent::ResponseIncomplete {
            sequence_number,
            response,
        }
    } else {
        OpenResponsesStreamEvent::ResponseCompleted {
            sequence_number,
            response,
        }
    }
}

/// Convert chat completion response to ResponseResource
fn chat_response_to_response_resource(
    chat_resp: &ChatCompletionResponse,
    request_id: String,
    model: String,
    metadata: Option<Value>,
    request_ctx: &RequestContext,
    shell_output_items: &[OutputItem],
    files: &[mistralrs_core::File],
) -> ResponseResource {
    let created_at = chat_resp.created;
    let mut resource = ResponseResource::new(request_id.clone(), model, created_at);
    resource.adapter_generation = chat_resp.adapter_generation.clone();

    let mut output_items = shell_output_items.to_vec();
    let mut output_text_parts = Vec::new();
    let mut reasoning_parts = Vec::new();
    let incomplete_details = incomplete_details_for_finish(
        chat_resp
            .choices
            .iter()
            .map(|choice| choice.finish_reason.as_str()),
    );

    for choice in &chat_resp.choices {
        let mut content_items = Vec::new();

        // Handle text content
        if let Some(text) = &choice.message.content {
            output_text_parts.push(text.clone());
            content_items.push(output_text_with_file_annotations(
                text.clone(),
                &request_id,
                files,
            ));
        }

        // Handle reasoning content
        if let Some(reasoning) = &choice.message.reasoning_content {
            reasoning_parts.push(reasoning.clone());
            output_items.push(OutputItem::reasoning(
                format!("rs_{}", Uuid::new_v4()),
                reasoning.clone(),
                ItemStatus::Completed,
            ));
        }

        // Handle tool calls - convert to function_call output items
        if let Some(tool_calls) = &choice.message.tool_calls {
            for tool_call in tool_calls {
                let (name, namespace) = request_ctx.split_tool_name(&tool_call.function.name);
                let item = OutputItem::function_call(
                    format!("fc_{}", Uuid::new_v4()),
                    tool_call.id.clone(),
                    name,
                    namespace,
                    tool_call.function.arguments.clone(),
                    ItemStatus::Completed,
                );
                output_items.push(item);
            }
        }

        // Create message output item if there's content
        if !content_items.is_empty() {
            let item = OutputItem::message(
                format!("msg_{}", Uuid::new_v4()),
                content_items,
                if incomplete_details.is_some() {
                    ItemStatus::Incomplete
                } else {
                    ItemStatus::Completed
                },
            );
            output_items.push(item);
        }
    }

    resource.status = if incomplete_details.is_some() {
        ResponseStatus::Incomplete
    } else {
        ResponseStatus::Completed
    };
    resource.incomplete_details = incomplete_details;
    resource.output = output_items;
    resource.output_text = if output_text_parts.is_empty() {
        None
    } else {
        Some(output_text_parts.join(""))
    };
    resource.reasoning = if reasoning_parts.is_empty() {
        None
    } else {
        Some(reasoning_parts.join(""))
    };
    resource.usage = Some(ResponseUsage::from(&chat_resp.usage));
    resource.metadata = metadata;
    resource.completed_at = Some(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs(),
    );

    // Populate request parameters from context
    resource.tools = request_ctx.tools.clone();
    resource.tool_choice = request_ctx.tool_choice.clone();
    resource.parallel_tool_calls = request_ctx.parallel_tool_calls;
    resource.text = request_ctx.text.clone();
    resource.temperature = request_ctx.temperature;
    resource.top_p = request_ctx.top_p;
    resource.presence_penalty = request_ctx.presence_penalty;
    resource.frequency_penalty = request_ctx.frequency_penalty;
    resource.top_logprobs = request_ctx.top_logprobs;
    resource.max_output_tokens = request_ctx.max_output_tokens;
    resource.max_tool_calls = request_ctx.max_tool_calls;
    resource.store = request_ctx.store;
    resource.background = request_ctx.background;

    resource
}

/// Parse OpenResponses request into internal format
async fn parse_openresponses_request(
    oairequest: OpenResponsesCreateRequest,
    state: SharedMistralRsState,
    tx: Sender<Response>,
    skill_store: Arc<SkillStore>,
) -> Result<(
    Request,
    bool,
    Option<Vec<Message>>,
    IncludeConfig,
    RequestContext,
)> {
    // parallel_tool_calls=false is accepted best-effort; max_tool_calls has no engine support
    if oairequest.max_tool_calls.is_some() {
        anyhow::bail!(
            "max_tool_calls is not supported. \
             mistral.rs does not currently support limiting the number of tool calls."
        );
    }

    if oairequest.max_output_tokens == Some(0) {
        anyhow::bail!("max_output_tokens must be at least 1.");
    }

    // Build request context to echo back request parameters
    // Must capture these before consuming oairequest
    let request_context = RequestContext {
        tools: oairequest.tools.clone(),
        tool_choice: oairequest.tool_choice.clone(),
        parallel_tool_calls: oairequest.parallel_tool_calls,
        text: oairequest.text.clone(),
        temperature: oairequest.temperature,
        top_p: oairequest.top_p,
        presence_penalty: oairequest.presence_penalty,
        frequency_penalty: oairequest.frequency_penalty,
        top_logprobs: oairequest.top_logprobs,
        max_output_tokens: oairequest.max_output_tokens,
        max_tool_calls: oairequest.max_tool_calls,
        store: oairequest.store,
        background: oairequest.background,
    };

    // Extract include config before consuming oairequest
    let include_config = IncludeConfig::new(oairequest.include.clone());

    // If previous_response_id is provided, get the full conversation history from cache
    let previous_messages = if let Some(prev_id) = &oairequest.previous_response_id {
        let cache = get_response_cache();
        match cache.get_conversation_history(prev_id) {
            Ok(Some(messages)) => Some(messages),
            Ok(None) => {
                return Err(ApiError::new(
                    ApiErrorKind::NotFound,
                    format!("Previous response with ID '{prev_id}' was not found."),
                    Some("previous_response_not_found"),
                    Some("previous_response_id"),
                )
                .into());
            }
            Err(error) => {
                MistralRs::maybe_log_error(state.clone(), error.as_ref());
                return Err(ApiError::internal().into());
            }
        }
    } else {
        None
    };

    // Get messages from input field
    let messages = oairequest.input.into_either();

    let mut final_messages = Vec::new();
    if let Some(prev_msgs) = previous_messages {
        final_messages.extend(prev_msgs);
    }
    match messages {
        Either::Left(msgs) => final_messages.extend(msgs),
        Either::Right(prompt) => {
            final_messages.push(Message {
                audio: None,
                content: Some(MessageContent::from_text(prompt)),
                role: "user".to_string(),
                name: None,
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            });
        }
    }

    if let Some(instructions) = oairequest.instructions.clone() {
        final_messages.insert(
            0,
            Message {
                audio: None,
                content: Some(MessageContent::from_text(instructions)),
                role: SYSTEM_ROLE.to_string(),
                name: None,
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
        );
    }

    let reasoning_effort = oairequest
        .reasoning
        .as_ref()
        .and_then(|reasoning| reasoning.effort);
    mistralrs_core::resolve_reasoning_controls(None, reasoning_effort)?;
    let reasoning_effort = reasoning_effort.map(|effort| effort.as_str().to_string());
    let enable_thinking = None;

    // Convert truncation enum to truncate_sequence bool
    let truncate_sequence = oairequest
        .truncation
        .map(|t| matches!(t, crate::responses_types::enums::TruncationStrategy::Auto));

    // Convert OpenResponses `text` field to `response_format`, falling back to legacy field
    let response_format = if let Some(text_config) = oairequest.text {
        text_config.format.map(|fmt| match fmt {
            TextFormat::Text => crate::openai::ResponseFormat::Text,
            TextFormat::JsonSchema {
                name,
                schema,
                strict: _,
            } => crate::openai::ResponseFormat::JsonSchema {
                json_schema: crate::openai::JsonSchemaResponseFormat {
                    name,
                    schema: schema.unwrap_or(serde_json::Value::Object(Default::default())),
                },
            },
            TextFormat::JsonObject => crate::openai::ResponseFormat::JsonObject,
        })
    } else {
        oairequest.response_format
    };

    // Convert to ChatCompletionRequest
    let chat_request = ChatCompletionRequest {
        modalities: None,
        audio: None,
        messages: Either::Left(final_messages.clone()),
        model: oairequest.model,
        adapter: oairequest.adapter,
        logit_bias: oairequest.logit_bias,
        logprobs: oairequest.logprobs,
        top_logprobs: oairequest.top_logprobs,
        max_tokens: oairequest.max_output_tokens,
        n_choices: oairequest.n_choices,
        presence_penalty: oairequest.presence_penalty,
        frequency_penalty: oairequest.frequency_penalty,
        repetition_penalty: oairequest.repetition_penalty,
        stop_seqs: oairequest.stop_seqs,
        ignore_eos: oairequest.ignore_eos,
        seed: oairequest.seed,
        temperature: oairequest.temperature,
        top_p: oairequest.top_p,
        stream: oairequest.stream,
        tools: oairequest.tools,
        tool_choice: oairequest.tool_choice,
        response_format,
        web_search_options: None,
        agent_permission: None,
        code_execution_permission: None,
        enable_shell: false,
        shell_skill_references: Vec::new(),
        session_id: None,
        max_tool_rounds: oairequest.max_tool_rounds,
        top_k: oairequest.top_k,
        grammar: oairequest.grammar,
        min_p: oairequest.min_p,
        dry_multiplier: oairequest.dry_multiplier,
        dry_base: oairequest.dry_base,
        dry_allowed_length: oairequest.dry_allowed_length,
        dry_sequence_breakers: oairequest.dry_sequence_breakers,
        enable_thinking,
        reasoning_max_tokens: oairequest.reasoning_max_tokens,
        truncate_sequence,
        reasoning_effort,
        chat_template_kwargs: None,
        files: oairequest.files,
    };

    let (request, is_streaming) = parse_chat_request(
        chat_request,
        ChatCompletionParseContext {
            state,
            tx,
            tool_dispatch_url: None,
            agent_approval_handler: None,
            agent_approval_notifier: None,
            tool_surface: OpenAiToolSurface::Responses,
            skill_store: Some(skill_store),
        },
    )
    .await?;
    Ok((
        request,
        is_streaming,
        Some(final_messages),
        include_config,
        request_context,
    ))
}

/// Create response endpoint - OpenResponses API
#[utoipa::path(
    post,
    tag = "Mistral.rs",
    path = "/v1/responses",
    request_body = OpenResponsesCreateRequest,
    responses((
        status = 200,
        description = "Response resource or server-sent response events",
        content(
            (ResponseResource = "application/json"),
            (OpenResponsesStreamEvent = "text/event-stream")
        )
    ))
)]
pub async fn create_response(
    State(state): ExtractedMistralRsState,
    Extension(skill_store): Extension<Arc<SkillStore>>,
    stream_outcome: Option<Extension<StreamOutcomeHandle>>,
    payload: std::result::Result<Json<OpenResponsesCreateRequest>, JsonRejection>,
) -> OpenResponsesResponder {
    let Json(mut oairequest) = match payload {
        Ok(request) => request,
        Err(error) => {
            return OpenResponsesResponder::ValidationError(Box::new(
                ApiError::from_json_rejection(error),
            ));
        }
    };
    if oairequest.background == Some(true) && oairequest.stream == Some(true) {
        return OpenResponsesResponder::ValidationError(Box::new(
            unsupported_background_stream_error(),
        ));
    }

    let (tx, rx) = create_response_channel(None);
    let requested_model = oairequest.model.clone();
    if let Err(error) =
        resolve_lora_adapter_model(&state, &mut oairequest.model, &mut oairequest.adapter)
    {
        return OpenResponsesResponder::ValidationError(Box::new(error));
    }
    let request_id = format!("resp_{}", Uuid::new_v4());
    let metadata = oairequest.metadata.clone();
    let store = oairequest.store.unwrap_or(true);
    let background = oairequest.background.unwrap_or(false);

    // Extract model_id for routing
    let model_id = if oairequest.model == "default" {
        None
    } else {
        Some(oairequest.model.clone())
    };

    let model_name = requested_model;

    let (request, is_streaming, conversation_history, _include_config, request_context) =
        match parse_openresponses_request(oairequest, state.clone(), tx, skill_store).await {
            Ok(parsed) => parsed,
            Err(error) => {
                return handle_completion_validation_error(state, error.into());
            }
        };

    // Handle background processing
    if background {
        let task_manager = get_background_task_manager();
        let task_id = task_manager.create_task(model_name.clone());

        // Return immediately with queued response
        let response = ResponseResource::new(
            task_id.clone(),
            model_name.clone(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_secs(),
        )
        .with_status(ResponseStatus::Queued)
        .with_metadata(metadata.clone().unwrap_or(Value::Null));

        // Spawn background task
        let state_clone = state.clone();
        let metadata_clone = metadata.clone();
        tokio::spawn(async move {
            let mut rx = rx;

            task_manager.mark_in_progress(&task_id);

            if let Err(e) =
                send_request_with_model(&state_clone, request, model_id.as_deref()).await
            {
                let error = classify_api_error(&state_clone, &e, ApiErrorKind::Internal);
                task_manager.mark_failed(&task_id, response_error_from_api_error(error));
                return;
            }

            // Wait for response. Files are reachable via GET /v1/files/{id}.
            let mut shell_output_items = Vec::new();
            let mut pending_shell_calls = HashMap::new();
            let mut files = Vec::new();
            let response = loop {
                match rx.recv().await {
                    Some(Response::AgenticToolCallProgress {
                        round,
                        tool_name,
                        phase,
                    }) => {
                        record_shell_progress_items(
                            &mut pending_shell_calls,
                            &mut shell_output_items,
                            round,
                            &tool_name,
                            &phase,
                        );
                        continue;
                    }
                    Some(Response::BlockDenoisingProgress(_)) => continue,
                    Some(Response::File(file)) => {
                        files.push(file);
                        continue;
                    }
                    other => break other,
                }
            };

            match response {
                Some(Response::Done(chat_resp)) => {
                    let response = chat_response_to_response_resource(
                        &chat_resp,
                        task_id.clone(),
                        model_name.clone(),
                        metadata_clone,
                        &request_context,
                        &shell_output_items,
                        &files,
                    );

                    // Store if requested
                    if store {
                        let cache = get_response_cache();
                        let _ = cache.store_response(task_id.clone(), response.clone());

                        if let Some(mut history) = conversation_history {
                            for choice in &chat_resp.choices {
                                if let Some(content) = &choice.message.content {
                                    history.push(Message {
                                        audio: None,
                                        content: Some(MessageContent::from_text(content.clone())),
                                        role: choice.message.role.clone(),
                                        name: None,
                                        tool_calls: None,
                                        tool_call_id: None,
                                        reasoning_content: choice.message.reasoning_content.clone(),
                                    });
                                }
                            }
                            let _ = cache.store_conversation_history(task_id.clone(), history);
                        }
                    }

                    task_manager.mark_completed(&task_id, response);
                }
                Some(Response::ModelError(msg, _partial_resp)) => {
                    MistralRs::maybe_log_error(state_clone, &ModelErrorMessage(msg.to_string()));
                    task_manager.mark_failed(
                        &task_id,
                        response_error_from_api_error(ApiError::model_error()),
                    );
                }
                Some(Response::ValidationError(e)) => {
                    let error =
                        classify_api_error(&state_clone, e.as_ref(), ApiErrorKind::InvalidRequest);
                    task_manager.mark_failed(&task_id, response_error_from_api_error(error));
                }
                Some(Response::InternalError(e)) => {
                    let error =
                        classify_api_error(&state_clone, e.as_ref(), ApiErrorKind::Internal);
                    task_manager.mark_failed(&task_id, response_error_from_api_error(error));
                }
                _ => {
                    task_manager.mark_failed(
                        &task_id,
                        response_error_from_api_error(ApiError::internal()),
                    );
                }
            }
        });

        return OpenResponsesResponder::Json(response);
    }

    if let Err(e) = send_request_with_model(&state, request, model_id.as_deref()).await {
        return handle_completion_validation_error(state, Box::new(e));
    }

    if is_streaming {
        let streamer = OpenResponsesStreamer::new(
            rx,
            state.clone(),
            request_id.clone(),
            model_name,
            metadata,
            store,
            conversation_history,
            request_context,
            stream_outcome.map(|Extension(handle)| handle),
        );

        let keep_alive_interval = get_keep_alive_interval();
        let sse = Sse::new(streamer)
            .keep_alive(KeepAlive::new().interval(Duration::from_millis(keep_alive_interval)));

        OpenResponsesResponder::Sse(sse)
    } else {
        // Non-streaming response. Files are reachable via GET /v1/files/{id}.
        let mut rx = rx;
        let mut shell_output_items = Vec::new();
        let mut pending_shell_calls = HashMap::new();
        let mut files = Vec::new();
        let response = loop {
            match rx.recv().await {
                Some(Response::AgenticToolCallProgress {
                    round,
                    tool_name,
                    phase,
                }) => {
                    record_shell_progress_items(
                        &mut pending_shell_calls,
                        &mut shell_output_items,
                        round,
                        &tool_name,
                        &phase,
                    );
                    continue;
                }
                Some(Response::BlockDenoisingProgress(_)) => continue,
                Some(Response::File(file)) => {
                    files.push(file);
                    continue;
                }
                other => break other,
            }
        };

        match response {
            Some(Response::Done(chat_resp)) => {
                let response = chat_response_to_response_resource(
                    &chat_resp,
                    request_id.clone(),
                    model_name.clone(),
                    metadata,
                    &request_context,
                    &shell_output_items,
                    &files,
                );

                // Store if requested
                if store {
                    let cache = get_response_cache();
                    let _ = cache.store_response(request_id.clone(), response.clone());

                    if let Some(mut history) = conversation_history {
                        for choice in &chat_resp.choices {
                            if let Some(content) = &choice.message.content {
                                history.push(Message {
                                    audio: None,
                                    content: Some(MessageContent::from_text(content.clone())),
                                    role: choice.message.role.clone(),
                                    name: None,
                                    tool_calls: None,
                                    tool_call_id: None,
                                    reasoning_content: choice.message.reasoning_content.clone(),
                                });
                            }
                        }
                        let _ = cache.store_conversation_history(request_id, history);
                    }
                }

                OpenResponsesResponder::Json(response)
            }
            Some(Response::ModelError(msg, partial_resp)) => {
                MistralRs::maybe_log_error(state.clone(), &ModelErrorMessage(msg.to_string()));
                let mut response = chat_response_to_response_resource(
                    &partial_resp,
                    request_id.clone(),
                    model_name,
                    metadata,
                    &request_context,
                    &shell_output_items,
                    &files,
                );
                response.error = Some(response_error_from_api_error(ApiError::model_error()));
                response.status = ResponseStatus::Failed;

                if store {
                    let cache = get_response_cache();
                    let _ = cache.store_response(request_id.clone(), response.clone());
                }

                OpenResponsesResponder::ModelError(msg.to_string(), response)
            }
            Some(Response::ValidationError(e)) => handle_completion_validation_error(state, e),
            Some(Response::InternalError(e)) => handle_completion_error(state, e),
            _ => handle_completion_error(state, anyhow::anyhow!("Unexpected response type").into()),
        }
    }
}

fn response_not_found_error(response_id: &str) -> ApiError {
    ApiError::new(
        ApiErrorKind::NotFound,
        format!("Response with ID '{response_id}' was not found."),
        Some("response_not_found"),
        Some("response_id"),
    )
}

/// Get response by ID endpoint
#[utoipa::path(
    get,
    tag = "Mistral.rs",
    path = "/v1/responses/{response_id}",
    params(("response_id" = String, Path, description = "The ID of the response to retrieve")),
    responses((status = 200, description = "Response object", body = ResponseResource))
)]
pub async fn get_response(
    State(state): ExtractedMistralRsState,
    Path(response_id): Path<String>,
) -> impl IntoResponse {
    // First check background tasks
    let task_manager = get_background_task_manager();
    if let Some(response) = task_manager.get_response(&response_id) {
        return (StatusCode::OK, Json(response)).into_response();
    }

    // Then check cache
    let cache = get_response_cache();
    match cache.get_response(&response_id) {
        Ok(Some(response)) => (StatusCode::OK, Json(response)).into_response(),
        Ok(None) => openai_error_response(response_not_found_error(&response_id)),
        Err(error) => openai_error_response(classify_api_error(
            &state,
            error.as_ref(),
            ApiErrorKind::Internal,
        )),
    }
}

/// Delete response by ID endpoint
#[utoipa::path(
    delete,
    tag = "Mistral.rs",
    path = "/v1/responses/{response_id}",
    params(("response_id" = String, Path, description = "The ID of the response to delete")),
    responses((status = 200, description = "Response deleted"))
)]
pub async fn delete_response(
    State(state): ExtractedMistralRsState,
    Path(response_id): Path<String>,
) -> impl IntoResponse {
    // Delete from background tasks
    let task_manager = get_background_task_manager();
    let task_deleted = task_manager.delete_task(&response_id);

    // Delete from cache
    let cache = get_response_cache();
    match cache.delete_response(&response_id) {
        Ok(cache_deleted) => {
            if task_deleted || cache_deleted {
                (
                    StatusCode::OK,
                    Json(serde_json::json!({
                        "deleted": true,
                        "id": response_id,
                        "object": "response.deleted"
                    })),
                )
                    .into_response()
            } else {
                openai_error_response(response_not_found_error(&response_id))
            }
        }
        Err(error) => openai_error_response(classify_api_error(
            &state,
            error.as_ref(),
            ApiErrorKind::Internal,
        )),
    }
}

/// Cancel response endpoint
#[utoipa::path(
    post,
    tag = "Mistral.rs",
    path = "/v1/responses/{response_id}/cancel",
    params(("response_id" = String, Path, description = "The ID of the response to cancel")),
    responses((status = 200, description = "Response cancelled", body = ResponseResource))
)]
pub async fn cancel_response(
    State(state): ExtractedMistralRsState,
    Path(response_id): Path<String>,
) -> impl IntoResponse {
    let task_manager = get_background_task_manager();

    if task_manager.request_cancel(&response_id) {
        task_manager.mark_cancelled(&response_id);
    }
    if let Some(response) = task_manager.get_response(&response_id) {
        return (StatusCode::OK, Json(response)).into_response();
    }

    let cache = get_response_cache();
    match cache.get_response(&response_id) {
        Ok(Some(response)) => (StatusCode::OK, Json(response)).into_response(),
        Ok(None) => openai_error_response(response_not_found_error(&response_id)),
        Err(error) => openai_error_response(classify_api_error(
            &state,
            error.as_ref(),
            ApiErrorKind::Internal,
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn stream_error_matches_openai_shape() {
        let event = OpenResponsesStreamEvent::Error {
            sequence_number: 7,
            code: "invalid_request".to_string(),
            message: "Invalid model.".to_string(),
            param: Some("model".to_string()),
        };

        assert_eq!(
            serde_json::to_value(event).unwrap(),
            json!({
                "type": "error",
                "sequence_number": 7,
                "code": "invalid_request",
                "message": "Invalid model.",
                "param": "model"
            })
        );
    }

    #[tokio::test]
    async fn unsupported_background_stream_is_a_typed_bad_request() {
        let responder = OpenResponsesResponder::ValidationError(Box::new(
            unsupported_background_stream_error(),
        ));

        let response = responder.into_response();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&body).unwrap(),
            json!({
                "error": {
                    "message": "`background: true` with `stream: true` is not supported by this server.",
                    "type": "invalid_request_error",
                    "param": "background,stream",
                    "code": "unsupported_parameter_combination"
                }
            })
        );
    }

    #[tokio::test]
    async fn validation_responder_preserves_typed_not_found_error() {
        let responder = OpenResponsesResponder::ValidationError(Box::new(ApiError::new(
            ApiErrorKind::NotFound,
            "The requested model does not exist.",
            Some("model_not_found"),
            Some("model"),
        )));

        let response = responder.into_response();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&body).unwrap(),
            json!({
                "error": {
                    "message": "The requested model does not exist.",
                    "type": "invalid_request_error",
                    "param": "model",
                    "code": "model_not_found"
                }
            })
        );
    }

    #[tokio::test]
    async fn model_responder_hides_internal_message_and_partial_response() {
        let partial = ResponseResource::new("resp_test".to_string(), "model".to_string(), 0);
        let responder =
            OpenResponsesResponder::ModelError("private backend failure".to_string(), partial);

        let response = responder.into_response();
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&body).unwrap(),
            json!({
                "error": {
                    "message": "The model failed to process the request.",
                    "type": "server_error",
                    "param": null,
                    "code": "model_error"
                }
            })
        );
    }

    #[test]
    fn ignore_eos_defaults_false_and_accepts_true() {
        let default: OpenResponsesCreateRequest =
            serde_json::from_value(json!({"input": "hello"})).unwrap();
        let enabled: OpenResponsesCreateRequest =
            serde_json::from_value(json!({"input": "hello", "ignore_eos": true})).unwrap();

        assert!(!default.ignore_eos);
        assert!(enabled.ignore_eos);
    }

    #[test]
    fn request_accepts_sampling_seed() {
        let request: OpenResponsesCreateRequest =
            serde_json::from_value(json!({"input": "hello", "seed": 42})).unwrap();

        assert_eq!(request.seed, Some(42));
    }

    #[test]
    fn namespace_tools_round_trip_through_request_and_output() {
        let request: OpenResponsesCreateRequest = serde_json::from_value(json!({
            "input": [
                { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": "hi" }] },
                { "type": "message", "role": "assistant", "content": [{ "type": "output_text", "text": "ok" }] },
                { "type": "reasoning", "id": "rs_1", "summary": [],
                  "content": [{ "type": "reasoning_text", "text": "thinking" }] },
                { "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "close_agent",
                  "namespace": "multi_agent_v1", "arguments": "{}" },
                { "type": "function_call_output", "id": "fco_1", "call_id": "call_1", "output": "done" }
            ],
            "tools": [
                { "type": "function", "name": "exec_command" },
                { "type": "namespace", "name": "multi_agent_v1", "tools": [
                    { "type": "function", "name": "close_agent" }
                ] },
                { "type": "web_search", "external_web_access": false }
            ]
        }))
        .unwrap();

        let OpenResponsesInput::Items(items) = request.input else {
            panic!("expected item input");
        };
        let messages = convert_input_items_to_messages(items);
        let call = messages[2].tool_calls.as_ref().unwrap();
        assert_eq!(call[0].function.name, "multi_agent_v1.close_agent");

        let ctx = RequestContext {
            tools: request.tools,
            ..Default::default()
        };
        assert_eq!(
            ctx.split_tool_name("multi_agent_v1.close_agent"),
            (
                "close_agent".to_string(),
                Some("multi_agent_v1".to_string())
            )
        );
        assert_eq!(
            ctx.split_tool_name("exec_command"),
            ("exec_command".to_string(), None)
        );

        let item = OutputItem::function_call(
            "fc_x".to_string(),
            "call_x".to_string(),
            "exec_command".to_string(),
            None,
            "{}".to_string(),
            ItemStatus::Completed,
        );
        assert!(!serde_json::to_string(&item).unwrap().contains("namespace"));
    }

    #[test]
    fn roles_pass_through_and_text_parts_collapse() {
        let items: Vec<InputItem> = serde_json::from_value(json!([
            { "type": "message", "role": "developer", "content": [
                { "type": "input_text", "text": "a" }, { "type": "input_text", "text": "b" } ] },
            { "type": "message", "role": "user", "content": [
                { "type": "input_text", "text": "hi" },
                { "type": "input_image", "image_url": "http://x/y.png" } ] }
        ]))
        .unwrap();
        let messages = convert_input_items_to_messages(items);
        assert_eq!(messages[0].role, "developer");
        assert_eq!(
            messages[0].content.as_ref().unwrap().as_text().as_deref(),
            Some("a\n\nb")
        );
        assert!(messages[1].content.as_ref().unwrap().as_text().is_none());
    }

    #[test]
    fn message_output_item_reuses_id_across_stream_lifecycle() {
        let message_item = MessageOutputItemState::new();
        let added = message_item.added_item();
        let done = message_item.item_with_text(
            "hello".to_string(),
            "resp_test",
            &[],
            ItemStatus::Completed,
        );
        let mut response = ResponseResource::new("resp_test".to_string(), "model".to_string(), 0);
        response.output.push(done.clone());

        assert_eq!(added.id(), done.id());
        assert_eq!(done.id(), response.output[0].id());
        assert_eq!(added.status(), ItemStatus::InProgress);
        assert_eq!(done.status(), ItemStatus::Completed);

        let OutputItem::Message { content, .. } = done else {
            panic!("expected message output item");
        };
        let [OutputContent::OutputText { text, .. }] = content.as_slice() else {
            panic!("expected one output text content part");
        };
        assert_eq!(text, "hello");
    }

    #[test]
    fn response_resource_preserves_the_request_facing_model() {
        let mut chat_response = ChatCompletionResponse {
            id: "chatcmpl_test".to_string(),
            choices: Vec::new(),
            created: 1,
            model: "base-model".to_string(),
            system_fingerprint: "local".to_string(),
            object: "chat.completion".to_string(),
            usage: mistralrs_core::Usage {
                completion_tokens: 8,
                prompt_tokens: 12,
                total_tokens: 20,
                prompt_tokens_details: Some(mistralrs_core::PromptTokensDetails {
                    cached_tokens: 8,
                }),
                completion_tokens_details: Some(mistralrs_core::CompletionTokensDetails {
                    reasoning_tokens: 3,
                }),
                avg_tok_per_sec: 0.0,
                avg_prompt_tok_per_sec: 0.0,
                avg_compl_tok_per_sec: 0.0,
                total_time_sec: 0.0,
                total_prompt_time_sec: 0.0,
                total_completion_time_sec: 0.0,
            },
            adapter_generation: Some("generation".to_string()),
            agentic_tool_calls: None,
            files: None,
            session_id: None,
        };

        let response = chat_response_to_response_resource(
            &chat_response,
            "resp_test".to_string(),
            "base-model::production".to_string(),
            None,
            &RequestContext::default(),
            &[],
            &[],
        );

        assert_eq!(response.model, "base-model::production");
        assert_eq!(response.adapter_generation.as_deref(), Some("generation"));
        let usage = response.usage.unwrap();
        assert_eq!(usage.input_tokens, 12);
        assert_eq!(usage.input_tokens_details.unwrap().cached_tokens, Some(8));
        assert_eq!(usage.output_tokens, 8);
        assert_eq!(usage.total_tokens, 20);
        assert_eq!(
            usage.output_tokens_details.unwrap().reasoning_tokens,
            Some(3)
        );

        chat_response.usage.completion_tokens_details =
            Some(mistralrs_core::CompletionTokensDetails {
                reasoning_tokens: 0,
            });
        let usage = serde_json::to_value(ResponseUsage::from(&chat_response.usage)).unwrap();
        assert_eq!(usage["output_tokens_details"]["reasoning_tokens"], 0);
        chat_response.usage.completion_tokens_details = None;
        let usage = serde_json::to_value(ResponseUsage::from(&chat_response.usage)).unwrap();
        assert!(usage.get("output_tokens_details").is_none());
    }

    fn text_chat_response(finish_reason: &str) -> ChatCompletionResponse {
        ChatCompletionResponse {
            id: "chatcmpl_test".to_string(),
            choices: vec![mistralrs_core::Choice {
                finish_reason: finish_reason.to_string(),
                stop_sequence: None,
                index: 0,
                message: mistralrs_core::ResponseMessage {
                    audio: None,
                    content: Some("Once upon a".to_string()),
                    role: "assistant".to_string(),
                    tool_calls: None,
                    reasoning_content: None,
                },
                logprobs: None,
            }],
            created: 1,
            model: "model".to_string(),
            system_fingerprint: "local".to_string(),
            object: "chat.completion".to_string(),
            usage: mistralrs_core::Usage {
                completion_tokens: 3,
                prompt_tokens: 5,
                total_tokens: 8,
                prompt_tokens_details: None,
                completion_tokens_details: None,
                avg_tok_per_sec: 0.0,
                avg_prompt_tok_per_sec: 0.0,
                avg_compl_tok_per_sec: 0.0,
                total_time_sec: 0.0,
                total_prompt_time_sec: 0.0,
                total_completion_time_sec: 0.0,
            },
            adapter_generation: None,
            agentic_tool_calls: None,
            files: None,
            session_id: None,
        }
    }

    fn response_json(finish_reason: &str) -> Value {
        let response = chat_response_to_response_resource(
            &text_chat_response(finish_reason),
            "resp_test".to_string(),
            "model".to_string(),
            None,
            &RequestContext::default(),
            &[],
            &[],
        );
        serde_json::to_value(response).unwrap()
    }

    #[test]
    fn response_cut_by_token_limit_is_incomplete() {
        let response = response_json("length");
        assert_eq!(response["status"], "incomplete");
        assert_eq!(
            response["incomplete_details"],
            json!({"reason": "max_output_tokens"})
        );
        assert_eq!(response["output"][0]["status"], "incomplete");
    }

    #[test]
    fn response_finished_by_the_model_is_completed() {
        let response = response_json("stop");
        assert_eq!(response["status"], "completed");
        assert_eq!(response["incomplete_details"], Value::Null);
        assert_eq!(response["output"][0]["status"], "completed");
    }

    #[test]
    fn incomplete_response_streams_a_response_incomplete_event() {
        let mut response = ResponseResource::new("resp_test".to_string(), "model".to_string(), 0);
        assert_eq!(
            get_event_type(&terminal_event(1, response.clone())),
            "response.completed"
        );
        response.status = ResponseStatus::Incomplete;
        let event = terminal_event(1, response);
        assert_eq!(get_event_type(&event), "response.incomplete");
        assert_eq!(
            serde_json::to_value(event).unwrap()["type"],
            "response.incomplete"
        );
    }
}
