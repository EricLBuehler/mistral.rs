//! Interactive mode implementation

use directories::ProjectDirs;
use either::Either;
use indexmap::IndexMap;
use mistralrs_core::{
    speech_utils, AdapterSelection, AgentPermission, AgentToolKind, Constraint,
    DiffusionGenerationParams, DrySamplingParams, ImageGenerationResponseFormat, MessageContent,
    MistralRs, ModelCategory, NormalRequest, ReasoningEffort, Request, RequestMessage, Response,
    ResponseOk, SamplingParams, Usage, WebSearchOptions, TERMINATE_ALL_NEXT_STEP,
};
use regex::Regex;
use rustyline::{error::ReadlineError, history::History, DefaultEditor, Editor, Helper};
use serde_json::Value;
#[cfg(feature = "code-execution")]
use std::collections::VecDeque;
use std::{
    fs,
    io::{self, Write},
    path::PathBuf,
    sync::{atomic::Ordering, Arc, LazyLock, Mutex},
    time::Instant,
};
use tokio::sync::mpsc::{channel, Receiver};
use tracing::{error, info};

use mistralrs_server_core::util;
use mistralrs_server_core::video::parse_video_url;

const AGENTIC_PANEL_WIDTH: usize = 50;
const DENOISING_BAR_WIDTH: usize = 28;
const INTERACTIVE_FALLBACK_TEMPERATURE: f64 = 0.8;
const INTERACTIVE_FALLBACK_TOP_K: usize = 40;
const INTERACTIVE_FALLBACK_TOP_P: f64 = 0.95;
const INTERACTIVE_FALLBACK_MIN_P: f64 = 0.05;

#[cfg(feature = "code-execution")]
static RENDERED_CODE_CALLS: LazyLock<Mutex<VecDeque<String>>> =
    LazyLock::new(|| Mutex::new(VecDeque::new()));
#[cfg(feature = "code-execution")]
static APPROVAL_RENDERED_CODE_CALLS: LazyLock<Mutex<VecDeque<String>>> =
    LazyLock::new(|| Mutex::new(VecDeque::new()));
static AGENTIC_RENDER_LOCK: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));

fn exit_handler() {
    std::process::exit(0);
}

fn terminate_handler() {
    TERMINATE_ALL_NEXT_STEP.store(true, Ordering::SeqCst);
}

fn history_file_path() -> PathBuf {
    let proj_dirs = ProjectDirs::from("com", "", "mistral.rs")
        .expect("Could not determine project directories");
    let config_dir = proj_dirs.config_dir();

    // Ensure the directory exists:
    fs::create_dir_all(config_dir).expect("Failed to create config directory");

    // e.g. ~/.config/mistral.rs/history.txt
    config_dir.join("history.txt")
}

fn format_sampling_params(params: &SamplingParams) -> String {
    fn fmt_opt<T: std::fmt::Display>(v: &Option<T>) -> String {
        match v {
            Some(v) => v.to_string(),
            None => "off".to_string(),
        }
    }
    let mut parts = vec![
        format!("temp={}", fmt_opt(&params.temperature)),
        format!("top_k={}", fmt_opt(&params.top_k)),
        format!("top_p={}", fmt_opt(&params.top_p)),
        format!("min_p={}", fmt_opt(&params.min_p)),
    ];
    if params.frequency_penalty.is_some() {
        parts.push(format!("freq_pen={}", fmt_opt(&params.frequency_penalty)));
    }
    if params.presence_penalty.is_some() {
        parts.push(format!("pres_pen={}", fmt_opt(&params.presence_penalty)));
    }
    if params.repetition_penalty.is_some() {
        parts.push(format!("rep_pen={}", fmt_opt(&params.repetition_penalty)));
    }
    parts.join(", ")
}

fn build_prompt(
    do_search: bool,
    do_code_exec: bool,
    do_shell: bool,
    adapter: Option<&str>,
) -> String {
    let mut tags = Vec::new();
    if do_code_exec {
        tags.push("code".to_string());
    }
    if do_shell {
        tags.push("shell".to_string());
    }
    if do_search {
        tags.push("search".to_string());
    }
    if let Some(adapter) = adapter {
        tags.push(format!("lora:{adapter}"));
    }
    if tags.is_empty() {
        "> ".to_string()
    } else {
        format!("[{}] > ", tags.join(","))
    }
}

struct DenoisingProgress {
    active: bool,
}

impl DenoisingProgress {
    fn new() -> Self {
        Self { active: false }
    }

    fn clear(&mut self) {
        if self.active {
            eprint!("\r\x1b[K");
            io::stderr().flush().unwrap();
            self.active = false;
        }
    }

    fn render(&mut self, progress: &mistralrs_core::BlockDenoisingProgress) {
        if progress.final_block {
            self.clear();
            return;
        }

        let total_steps = progress.total_steps.max(1) as u64;
        let step = progress.step.min(progress.total_steps.max(1)) as u64;
        let status = if progress.finished {
            "stable"
        } else {
            "denoising"
        };
        let filled = (step as usize)
            .saturating_mul(DENOISING_BAR_WIDTH)
            .checked_div(total_steps as usize)
            .unwrap_or(0)
            .min(DENOISING_BAR_WIDTH);
        let empty = DENOISING_BAR_WIDTH - filled;
        eprint!(
            "\rblock diffusion [{}{}] {}/{} {}\x1b[K",
            "=".repeat(filled),
            " ".repeat(empty),
            step,
            total_steps,
            status,
        );
        io::stderr().flush().unwrap();
        self.active = true;
    }
}

fn read_line<H: Helper, I: History>(editor: &mut Editor<H, I>, prompt: &str) -> String {
    let r = editor.readline(prompt);
    match r {
        Err(ReadlineError::Interrupted) => {
            editor.save_history(&history_file_path()).unwrap();
            // Ctrl+C
            std::process::exit(0);
        }

        Err(ReadlineError::Eof) => {
            editor.save_history(&history_file_path()).unwrap();
            // CTRL-D
            std::process::exit(0);
        }

        Err(e) => {
            editor.save_history(&history_file_path()).unwrap();
            eprintln!("Error reading input: {e:?}");
            std::process::exit(1);
        }
        Ok(prompt) => {
            editor.add_history_entry(prompt.clone()).unwrap();
            prompt
        }
    }
}

static CTRLC_HANDLER: LazyLock<Mutex<&'static (dyn Fn() + Sync)>> =
    LazyLock::new(|| Mutex::new(&exit_handler));

pub struct OneshotInput {
    pub text: String,
    pub images: Vec<String>,
    pub videos: Vec<String>,
    pub audios: Vec<String>,
}

pub struct InteractiveConfig {
    pub do_search: bool,
    pub do_code_exec: bool,
    pub do_shell: bool,
    pub agent_permission: AgentPermission,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub adapter: Option<String>,
}

struct OneshotCtx {
    do_search: bool,
    do_code_exec: bool,
    do_shell: bool,
    agent_permission: AgentPermission,
    agent_approval_callback: Option<mistralrs_core::AgentToolApprovalCallback>,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<ReasoningEffort>,
    adapter: Option<String>,
}

pub async fn oneshot_mode(
    mistralrs: Arc<MistralRs>,
    input: OneshotInput,
    config: InteractiveConfig,
) {
    let InteractiveConfig {
        do_search,
        do_code_exec,
        do_shell,
        agent_permission,
        enable_thinking,
        reasoning_effort,
        adapter,
    } = config;
    let agent_approval_callback = cli_agent_approval_callback(agent_permission);
    let has_media =
        !input.images.is_empty() || !input.videos.is_empty() || !input.audios.is_empty();
    let ctx = OneshotCtx {
        do_search,
        do_code_exec,
        do_shell,
        agent_permission,
        agent_approval_callback,
        enable_thinking,
        reasoning_effort,
        adapter,
    };

    if has_media {
        oneshot_multimodal(mistralrs, ctx, input).await;
    } else {
        oneshot_text(mistralrs, ctx, input.text).await;
    }
}

async fn oneshot_text(mistralrs: Arc<MistralRs>, ctx: OneshotCtx, text: String) {
    let OneshotCtx {
        do_search,
        do_code_exec,
        do_shell,
        agent_permission,
        agent_approval_callback,
        enable_thinking,
        reasoning_effort,
        adapter,
    } = ctx;
    let sender = mistralrs.get_sender(None).unwrap();
    let sampling_params = interactive_sample_parameters(&mistralrs);

    let mut user_message: IndexMap<String, MessageContent> = IndexMap::new();
    user_message.insert("role".to_string(), Either::Left("user".to_string()));
    user_message.insert("content".to_string(), Either::Left(text));
    let messages = vec![user_message];

    let request_messages = RequestMessage::Chat {
        messages,
        enable_thinking,
        reasoning_effort,
    };

    let (tx, mut rx) = channel(10_000);
    let session_id = (do_code_exec || do_shell).then(|| uuid::Uuid::new_v4().to_string());
    let req = Request::Normal(Box::new(NormalRequest {
        audio_output: None,
        id: mistralrs.next_request_id(),
        queued_at: None,
        messages: request_messages,
        sampling_params: sampling_params.clone(),
        seed: None,
        response: tx,
        return_logprobs: false,
        is_streaming: true,
        constraint: Constraint::None,
        suffix: None,
        tool_choice: None,
        tools: None,
        logits_processors: None,
        return_raw_logits: false,
        web_search_options: do_search.then(WebSearchOptions::default),
        enable_code_execution: do_code_exec,
        enable_shell: do_shell,
        shell_options: None,
        code_execution_permission: None,
        code_execution_approval_notifier: None,
        agent_permission: Some(agent_permission),
        agent_approval_handler: agent_approval_callback
            .map(mistralrs_core::AgentToolApprovalHandler::from_sync),
        agent_approval_notifier: None,
        session_id,
        max_tool_rounds: None,
        tool_dispatch_url: None,
        model_id: None,
        adapter: adapter.map(AdapterSelection::alias),
        truncate_sequence: false,
        files: None,
        input_files: Vec::new(),
    }));
    sender.send(req).await.unwrap();
    let start_ttft = Instant::now();
    match stream_assistant_response(&mut rx, start_ttft).await {
        Ok((_, first_token_duration, last_usage)) => {
            print_stats(
                &mistralrs,
                &sampling_params,
                first_token_duration,
                last_usage,
            );
        }
        Err(e) => {
            error!("{e}");
        }
    }
    println!();
}

async fn oneshot_multimodal(mistralrs: Arc<MistralRs>, ctx: OneshotCtx, input: OneshotInput) {
    let OneshotCtx {
        do_search,
        do_code_exec,
        do_shell,
        agent_permission,
        agent_approval_callback,
        enable_thinking,
        reasoning_effort,
        adapter: _,
    } = ctx;
    let config = mistralrs.config(None).unwrap();
    let (prefixer, video_sampling) = match &config.category {
        ModelCategory::Multimodal {
            prefixer,
            video_sampling,
        } => (prefixer, *video_sampling),
        _ => {
            error!("--image/--video/--audio require a multimodal model, but the loaded model is not multimodal.");
            return;
        }
    };

    let sender = mistralrs.get_sender(None).unwrap();
    let sampling_params = interactive_sample_parameters(&mistralrs);

    let mut images = Vec::new();
    let mut audios = Vec::new();
    let mut videos = Vec::new();

    // Load images
    let mut image_indexes = Vec::new();
    for url in &input.images {
        match util::parse_image_url(url).await {
            Ok(image) => {
                info!("Loaded image: {url}");
                image_indexes.push(images.len());
                images.push(image);
            }
            Err(e) => {
                error!("Failed to load image {url}: {e}");
                return;
            }
        }
    }

    // Load audios
    let mut audio_indexes = Vec::new();
    for url in &input.audios {
        match util::parse_audio_url(url).await {
            Ok(audio) => {
                info!("Loaded audio: {url}");
                audio_indexes.push(audios.len());
                audios.push(audio);
            }
            Err(e) => {
                error!("Failed to load audio {url}: {e}");
                return;
            }
        }
    }

    // Load videos
    let mut video_indexes = Vec::new();
    for url in &input.videos {
        match parse_video_url(url, Some(video_sampling)).await {
            Ok(video) => {
                info!("Loaded video: {url}");
                video_indexes.push(videos.len());
                videos.push(video);
            }
            Err(e) => {
                error!("Failed to load video {url}: {e}");
                return;
            }
        }
    }

    // Build content parts
    let mut content_vec: Vec<IndexMap<String, Value>> = Vec::new();
    for _ in &input.images {
        content_vec.push(IndexMap::from([(
            "type".to_string(),
            Value::String("image".to_string()),
        )]));
    }
    for _ in &input.audios {
        content_vec.push(IndexMap::from([(
            "type".to_string(),
            Value::String("audio".to_string()),
        )]));
    }
    for _ in &input.videos {
        content_vec.push(IndexMap::from([(
            "type".to_string(),
            Value::String("video".to_string()),
        )]));
    }

    // Prefix the text with media context
    let mut prefixed_text = input.text.clone();
    if !image_indexes.is_empty() {
        prefixed_text = prefixer.prefix_image(image_indexes, &prefixed_text);
    }
    if !audio_indexes.is_empty() {
        prefixed_text = prefixer.prefix_audio(audio_indexes, &prefixed_text);
    }
    if !video_indexes.is_empty() {
        prefixed_text = prefixer.prefix_video(video_indexes, &prefixed_text);
    }
    content_vec.push(IndexMap::from([
        ("type".to_string(), Value::String("text".to_string())),
        ("text".to_string(), Value::String(prefixed_text)),
    ]));

    let mut user_message: IndexMap<String, MessageContent> = IndexMap::new();
    user_message.insert("role".to_string(), Either::Left("user".to_string()));
    user_message.insert("content".to_string(), Either::Right(content_vec));
    let messages = vec![user_message];

    let request_messages = RequestMessage::MultimodalChat {
        images,
        audios,
        videos,
        messages,
        enable_thinking,
        reasoning_effort,
    };

    let (tx, mut rx) = channel(10_000);
    let session_id = (do_code_exec || do_shell).then(|| uuid::Uuid::new_v4().to_string());
    let req = Request::Normal(Box::new(NormalRequest {
        audio_output: None,
        id: mistralrs.next_request_id(),
        queued_at: None,
        messages: request_messages,
        sampling_params: sampling_params.clone(),
        seed: None,
        response: tx,
        return_logprobs: false,
        is_streaming: true,
        constraint: Constraint::None,
        suffix: None,
        tool_choice: None,
        tools: None,
        logits_processors: None,
        return_raw_logits: false,
        web_search_options: do_search.then(WebSearchOptions::default),
        enable_code_execution: do_code_exec,
        enable_shell: do_shell,
        shell_options: None,
        code_execution_permission: None,
        code_execution_approval_notifier: None,
        agent_permission: Some(agent_permission),
        agent_approval_handler: agent_approval_callback
            .map(mistralrs_core::AgentToolApprovalHandler::from_sync),
        agent_approval_notifier: None,
        session_id,
        max_tool_rounds: None,
        tool_dispatch_url: None,
        model_id: None,
        adapter: None,
        truncate_sequence: false,
        files: None,
        input_files: Vec::new(),
    }));
    sender.send(req).await.unwrap();
    let start_ttft = Instant::now();
    match stream_assistant_response(&mut rx, start_ttft).await {
        Ok((_, first_token_duration, last_usage)) => {
            print_stats(
                &mistralrs,
                &sampling_params,
                first_token_duration,
                last_usage,
            );
        }
        Err(e) => {
            error!("{e}");
        }
    }
    println!();
}

fn print_stats(
    mistralrs: &Arc<MistralRs>,
    sampling_params: &SamplingParams,
    first_token_duration: Option<std::time::Duration>,
    last_usage: Option<Usage>,
) {
    if let Some(last_usage) = last_usage {
        println!();
        println!();
        println!("Stats:");
        if let Some(ttft) = first_token_duration {
            println!("CLI time to first token: {:.2?}s", ttft.as_secs_f32());
        }
        println!(
            "Prompt: {} tokens, {:.2} T/s",
            last_usage.prompt_tokens, last_usage.avg_prompt_tok_per_sec
        );
        println!(
            "Decode: {} tokens, {:.2} T/s",
            last_usage.completion_tokens, last_usage.avg_compl_tok_per_sec
        );
        if let Ok(logger) = mistralrs.get_logger(None) {
            let (prefix_hits, prefix_total) = logger.prefix_cache_stats();
            if prefix_total > 0 {
                println!(
                    "Prefix cache: {} hits / {} turns",
                    prefix_hits, prefix_total
                );
            }
            if let Some((hits, misses)) = logger.encoder_cache_stats() {
                if hits + misses > 0 {
                    println!("Encoder cache: {}/{} hits", hits, hits + misses);
                }
            }
        }
        println!("Sampling: {}", format_sampling_params(sampling_params));
    }
}

pub async fn interactive_mode(mistralrs: Arc<MistralRs>, config: InteractiveConfig) {
    let agent_approval_callback = cli_agent_approval_callback(config.agent_permission);
    match mistralrs.get_model_category(None) {
        Ok(ModelCategory::Text) => {
            text_interactive_mode(mistralrs, config, agent_approval_callback.clone()).await
        }
        Ok(ModelCategory::Multimodal { .. }) => {
            multimodal_interactive_mode(mistralrs, config, agent_approval_callback.clone()).await
        }
        Ok(ModelCategory::Diffusion) => {
            let InteractiveConfig {
                do_search,
                do_code_exec,
                do_shell,
                agent_permission,
                enable_thinking: _,
                reasoning_effort: _,
                adapter: _,
            } = config;
            diffusion_interactive_mode(
                mistralrs,
                do_search,
                do_code_exec,
                do_shell,
                agent_permission,
                agent_approval_callback.clone(),
            )
            .await
        }
        Ok(ModelCategory::Audio) => {
            let InteractiveConfig {
                do_search,
                do_code_exec,
                do_shell,
                agent_permission,
                enable_thinking,
                reasoning_effort: _,
                adapter: _,
            } = config;
            audio_interactive_mode(
                mistralrs,
                do_search,
                do_code_exec,
                do_shell,
                agent_permission,
                agent_approval_callback.clone(),
                enable_thinking,
            )
            .await
        }
        Ok(ModelCategory::Speech) => {
            let InteractiveConfig {
                do_search,
                do_code_exec,
                do_shell,
                agent_permission,
                enable_thinking: _,
                reasoning_effort: _,
                adapter: _,
            } = config;
            speech_interactive_mode(
                mistralrs,
                do_search,
                do_code_exec,
                do_shell,
                agent_permission,
                agent_approval_callback.clone(),
            )
            .await
        }
        Ok(ModelCategory::Embedding) => error!(
            "Embedding models do not support interactive mode. Use the server or Python/Rust APIs."
        ),
        Ok(ModelCategory::Decision { .. }) => error!(
            "Decision models use named questions. Use /v1/systemone or the Python/Rust decision APIs."
        ),
        Err(e) => eprintln!("Error getting model category: {e}"),
    }
}

const COMMAND_COMMANDS: &str = r#"
Commands:
- `/help`: Display this message.
- `/exit`: Quit interactive mode.
- `/system <system message here>`:
    Add a system message to the chat without running the model.
    Ex: `/system Always respond as a pirate.`
- `/clear`: Clear the chat history.
- `/adapter <alias>`: Use a loaded LoRA adapter for subsequent requests.
- `/adapter use <alias>`: Select an alias named `none` or `list`.
- `/adapter none`: Use the base model for subsequent requests.
- `/adapter list`: List loaded LoRA adapters.
- `/temperature <float>`: Set sampling temperature (0.0 to 2.0).
- `/topk <int>`: Set top-k sampling value (>0).
- `/topp <float>`: Set top-p sampling value in (0.0 to 1.0).
"#;

const TEXT_INTERACTIVE_HELP: &str = r#"
Welcome to interactive mode! Because this model is a text model, you can enter prompts and chat with the model.
"#;

const VISION_INTERACTIVE_HELP: &str = r#"
Welcome to interactive mode! Because this model is a multimodal model, you can enter prompts and chat with the model.

To specify a message with one or more images, audios, or videos, simply include the image/audio/video URL or path:

- `Describe these images: path/to/image1.jpg path/to/image2.png`
- `Describe the image and transcribe the audio: path/to/image1.jpg path/to/sound.mp3`
- `Describe this video: path/to/video.mp4`
"#;

const DIFFUSION_INTERACTIVE_HELP: &str = r#"
Welcome to interactive mode! Because this model is a diffusion model, you can enter prompts and the model will generate an image.

Commands:
- `/help`: Display this message.
- `/exit`: Quit interactive mode.
"#;

const SPEECH_INTERACTIVE_HELP: &str = r#"
Welcome to interactive mode! Because this model is a speech generation model, you can enter prompts and the model will generate audio.

Commands:
- `/help`: Display this message.
- `/exit`: Quit interactive mode.
"#;

const HELP_CMD: &str = "/help";
const EXIT_CMD: &str = "/exit";
const SYSTEM_CMD: &str = "/system";
const CLEAR_CMD: &str = "/clear";
const ADAPTER_CMD: &str = "/adapter";
const TEMPERATURE_CMD: &str = "/temperature";
const TOPK_CMD: &str = "/topk";
const TOPP_CMD: &str = "/topp";

/// Regex string used to extract image URLs from prompts.
const IMAGE_REGEX: &str = r#"((?:https?://|file://)?\S+?\.(?:png|jpe?g|bmp|gif|webp)(?:\?\S+?)?)"#;
const AUDIO_REGEX: &str = r#"((?:https?://|file://)?\S+?\.(?:wav|mp3|flac|ogg)(?:\?\S+?)?)"#;
const VIDEO_REGEX: &str =
    r#"((?:https?://|file://)?\S+?\.(?:mp4|avi|mov|mkv|webm|gif|m4v)(?:\?\S+?)?)"#;

fn interactive_fallback_sample_parameters() -> SamplingParams {
    SamplingParams {
        temperature: Some(INTERACTIVE_FALLBACK_TEMPERATURE),
        top_k: Some(INTERACTIVE_FALLBACK_TOP_K),
        top_p: Some(INTERACTIVE_FALLBACK_TOP_P),
        min_p: Some(INTERACTIVE_FALLBACK_MIN_P),
        top_n_logprobs: 0,
        frequency_penalty: None,
        presence_penalty: None,
        repetition_penalty: None,
        max_len: None,
        reasoning_max_tokens: None,
        stop_toks: None,
        ignore_eos: false,
        logits_bias: None,
        n_choices: 1,
        dry_params: Some(DrySamplingParams::default()),
    }
}

fn interactive_sample_parameters(mistralrs: &Arc<MistralRs>) -> SamplingParams {
    match mistralrs
        .config(None)
        .ok()
        .and_then(|cfg| cfg.generation_defaults)
    {
        Some(defaults) => {
            let mut params = SamplingParams {
                dry_params: Some(DrySamplingParams::default()),
                ..SamplingParams::neutral()
            };
            params.apply_model_defaults(&defaults);
            params
        }
        None => interactive_fallback_sample_parameters(),
    }
}

/// Handles sampling commands (\temperature, \topk, \topp) and updates the sampling_params accordingly.
/// Returns true if the prompt was a handled sampling command, otherwise false.
fn handle_sampling_command(prompt: &str, sampling_params: &mut SamplingParams) -> bool {
    let mut parts = prompt.trim().splitn(2, char::is_whitespace);
    let command = parts.next().unwrap_or_default();
    let argument = parts.next().map(str::trim);
    if command == TEMPERATURE_CMD {
        if let Some(value) = argument {
            match value.parse::<f64>() {
                Ok(v) if (0.0..=2.0).contains(&v) => {
                    sampling_params.temperature = Some(v);
                    info!("Set temperature to {v}");
                }
                Ok(_) => {
                    println!("Error: temperature must be in [0.0, 2.0]");
                }
                Err(_) => println!("Error: format is `{TEMPERATURE_CMD} <float>`"),
            }
        } else {
            println!("Error: format is `{TEMPERATURE_CMD} <float>`");
        }
        return true;
    }
    if command == TOPK_CMD {
        if let Some(value) = argument {
            match value.parse::<usize>() {
                Ok(v) if v > 0 => {
                    sampling_params.top_k = Some(v);
                    info!("Set top-k to {v}");
                }
                Ok(_) => {
                    println!("Error: top-k must be a positive integer");
                }
                Err(_) => println!("Error: format is `{TOPK_CMD} <int>`"),
            }
        } else {
            println!("Error: format is `{TOPK_CMD} <int>`");
        }
        return true;
    }
    if command == TOPP_CMD {
        if let Some(value) = argument {
            match value.parse::<f64>() {
                Ok(v) if v > 0.0 && v <= 1.0 => {
                    sampling_params.top_p = Some(v);
                    info!("Set top-p to {v}");
                }
                Ok(_) => {
                    println!("Error: top-p must be in (0.0, 1.0]");
                }
                Err(_) => println!("Error: format is `{TOPP_CMD} <float>`"),
            }
        } else {
            println!("Error: format is `{TOPP_CMD} <float>`");
        }
        return true;
    }
    false
}

async fn handle_adapter_command(
    mistralrs: &MistralRs,
    prompt: &str,
    adapter: &mut Option<String>,
) -> bool {
    let Some(command) = parse_adapter_command(prompt) else {
        return false;
    };

    match command {
        AdapterCommand::Invalid => {
            println!("Error: format is `{ADAPTER_CMD} <alias|none|list>`")
        }
        AdapterCommand::Base => {
            *adapter = None;
            info!("Using the base model.");
        }
        AdapterCommand::List => match mistralrs.list_lora_adapters(None).await {
            Ok(adapters) if adapters.is_empty() => println!("No LoRA adapters are loaded."),
            Ok(adapters) => {
                println!("Loaded LoRA adapters:");
                for loaded in adapters {
                    let selected = adapter.as_deref() == Some(loaded.alias.as_str());
                    let marker = if selected { " (selected)" } else { "" };
                    println!("- {}{marker}", loaded.alias);
                }
            }
            Err(error) => println!("Error: {error}"),
        },
        AdapterCommand::Select(alias) => match mistralrs.list_lora_adapters(None).await {
            Ok(adapters) if adapters.iter().any(|loaded| loaded.alias == alias) => {
                *adapter = Some(alias.to_string());
                info!("Using LoRA adapter `{alias}`.");
            }
            Ok(_) => println!("Error: LoRA adapter alias `{alias}` is not loaded"),
            Err(error) => println!("Error: {error}"),
        },
    }
    true
}

#[derive(Debug, Eq, PartialEq)]
enum AdapterCommand<'a> {
    Invalid,
    Base,
    List,
    Select(&'a str),
}

fn parse_adapter_command(prompt: &str) -> Option<AdapterCommand<'_>> {
    let argument = if prompt == ADAPTER_CMD {
        ""
    } else {
        prompt.strip_prefix("/adapter ")?.trim()
    };
    Some(match argument {
        "" => AdapterCommand::Invalid,
        "none" => AdapterCommand::Base,
        "list" => AdapterCommand::List,
        argument => match argument.strip_prefix("use ").map(str::trim) {
            Some("") => AdapterCommand::Invalid,
            Some(alias) => AdapterCommand::Select(alias),
            None => AdapterCommand::Select(argument),
        },
    })
}

async fn text_interactive_mode(
    mistralrs: Arc<MistralRs>,
    config: InteractiveConfig,
    agent_approval_callback: Option<mistralrs_core::AgentToolApprovalCallback>,
) {
    let InteractiveConfig {
        do_search,
        do_code_exec,
        do_shell,
        agent_permission,
        enable_thinking,
        reasoning_effort,
        mut adapter,
    } = config;
    let sender = mistralrs.get_sender(None).unwrap();
    let mut messages: Vec<IndexMap<String, MessageContent>> = Vec::new();
    let tool_session_id = uuid::Uuid::new_v4().to_string();

    let mut sampling_params = interactive_sample_parameters(&mistralrs);

    info!("Starting interactive loop with sampling params: {sampling_params:?}");
    println!(
        "{}{TEXT_INTERACTIVE_HELP}{COMMAND_COMMANDS}\nSampling: {}\n{}",
        "=".repeat(20),
        format_sampling_params(&sampling_params),
        "=".repeat(20)
    );

    // Set the handler to process exit
    *CTRLC_HANDLER.lock().unwrap() = &exit_handler;

    ctrlc::set_handler(move || CTRLC_HANDLER.lock().unwrap()())
        .expect("Failed to set CTRL-C handler for interactive mode");

    let mut rl = DefaultEditor::new().expect("Failed to open input");
    let _ = rl.load_history(&history_file_path());
    'outer: loop {
        // Set the handler to process exit
        *CTRLC_HANDLER.lock().unwrap() = &exit_handler;

        let prompt = read_line(
            &mut rl,
            &build_prompt(do_search, do_code_exec, do_shell, adapter.as_deref()),
        );

        let prompt_trimmed = prompt.as_str().trim();
        if prompt_trimmed.is_empty() {
            continue;
        }
        if handle_sampling_command(prompt_trimmed, &mut sampling_params) {
            continue;
        }
        if handle_adapter_command(&mistralrs, prompt_trimmed, &mut adapter).await {
            continue;
        }
        match prompt_trimmed {
            HELP_CMD => {
                println!(
                    "{}{TEXT_INTERACTIVE_HELP}{COMMAND_COMMANDS}{}",
                    "=".repeat(20),
                    "=".repeat(20)
                );
                continue;
            }
            EXIT_CMD => {
                break;
            }
            CLEAR_CMD => {
                messages.clear();
                info!("Cleared chat history.");
                continue;
            }
            _ if prompt_trimmed.starts_with(SYSTEM_CMD) => {
                let parsed = match &prompt_trimmed.split(SYSTEM_CMD).collect::<Vec<_>>()[..] {
                    &["", a] => a.trim(),
                    _ => {
                        println!("Error: Setting the system command should be done with this format: `{SYSTEM_CMD} This is a system message.`");
                        continue;
                    }
                };
                info!("Set system message to `{parsed}`.");
                let mut user_message: IndexMap<String, MessageContent> = IndexMap::new();
                user_message.insert("role".to_string(), Either::Left("system".to_string()));
                user_message.insert("content".to_string(), Either::Left(parsed.to_string()));
                messages.push(user_message);
                continue;
            }
            message => {
                let mut user_message: IndexMap<String, MessageContent> = IndexMap::new();
                user_message.insert("role".to_string(), Either::Left("user".to_string()));
                user_message.insert("content".to_string(), Either::Left(message.to_string()));
                messages.push(user_message);
            }
        }

        // Set the handler to terminate all seqs, so allowing cancelling running
        *CTRLC_HANDLER.lock().unwrap() = &terminate_handler;

        let request_messages = RequestMessage::Chat {
            messages: messages.clone(),
            enable_thinking,
            reasoning_effort,
        };

        let (tx, mut rx) = channel(10_000);
        let req = Request::Normal(Box::new(NormalRequest {
            audio_output: None,
            id: mistralrs.next_request_id(),
            queued_at: None,
            messages: request_messages,
            sampling_params: sampling_params.clone(),
            seed: None,
            response: tx,
            return_logprobs: false,
            is_streaming: true,
            constraint: Constraint::None,
            suffix: None,
            tool_choice: None,
            tools: None,
            logits_processors: None,
            return_raw_logits: false,
            web_search_options: do_search.then(WebSearchOptions::default),
            enable_code_execution: do_code_exec,
            enable_shell: do_shell,
            shell_options: None,
            code_execution_permission: None,
            code_execution_approval_notifier: None,
            agent_permission: Some(agent_permission),
            agent_approval_handler: agent_approval_callback
                .clone()
                .map(mistralrs_core::AgentToolApprovalHandler::from_sync),
            agent_approval_notifier: None,
            session_id: if do_code_exec || do_shell {
                Some(tool_session_id.clone())
            } else {
                None
            },
            max_tool_rounds: None,
            tool_dispatch_url: None,
            model_id: None,
            adapter: adapter.clone().map(AdapterSelection::alias),
            truncate_sequence: false,
            files: None,
            input_files: Vec::new(),
        }));
        sender.send(req).await.unwrap();
        let start_ttft = Instant::now();
        let (assistant_output, first_token_duration, last_usage) =
            match stream_assistant_response(&mut rx, start_ttft).await {
                Ok(response) => response,
                Err(e) => {
                    error!("{e}");
                    break 'outer;
                }
            };

        if let Some(last_usage) = last_usage {
            println!();
            println!();
            println!("Stats:");
            if let Some(ttft) = first_token_duration {
                println!("CLI time to first token: {:.2?}s", ttft.as_secs_f32());
            }
            println!(
                "Prompt: {} tokens, {:.2} T/s",
                last_usage.prompt_tokens, last_usage.avg_prompt_tok_per_sec
            );
            println!(
                "Decode: {} tokens, {:.2} T/s",
                last_usage.completion_tokens, last_usage.avg_compl_tok_per_sec
            );
            if let Ok(logger) = mistralrs.get_logger(None) {
                let (prefix_hits, prefix_total) = logger.prefix_cache_stats();
                if prefix_total > 0 {
                    println!(
                        "Prefix cache: {} hits / {} turns",
                        prefix_hits, prefix_total
                    );
                }
            }
            println!("Sampling: {}", format_sampling_params(&sampling_params));
        }
        messages.push(assistant_output.into_message());
        println!();
    }

    rl.save_history(&history_file_path()).unwrap();
}

fn parse_files_and_message(input: &str, regex: &Regex) -> (Vec<String>, String) {
    // Collect all URLs
    let urls: Vec<String> = regex
        .captures_iter(input)
        .filter_map(|cap| {
            cap.get(1).map(|m| {
                m.as_str()
                    .trim_end_matches(|c: char| {
                        matches!(
                            c,
                            '.' | ',' | ';' | ':' | '!' | '?' | ')' | ']' | '}' | '"' | '\''
                        )
                    })
                    .to_string()
            })
        })
        .collect();
    // Remove the URLs from the input to get the message text
    let text = regex.replace_all(input, "").trim().to_string();
    (urls, text)
}

#[cfg(feature = "code-execution")]
fn remember_code_call(queue: &LazyLock<Mutex<VecDeque<String>>>, code: &str) {
    const MAX_REMEMBERED_CALLS: usize = 16;

    let mut calls = queue.lock().unwrap();
    if calls.len() >= MAX_REMEMBERED_CALLS {
        calls.pop_front();
    }
    calls.push_back(code.to_string());
}

#[cfg(feature = "code-execution")]
fn take_code_call(queue: &LazyLock<Mutex<VecDeque<String>>>, code: &str) -> bool {
    let mut calls = queue.lock().unwrap();
    let Some(index) = calls.iter().position(|c| c == code) else {
        return false;
    };
    calls.remove(index);
    true
}

#[cfg(feature = "code-execution")]
fn print_code_call_panel(tool_name: &str, code: &str) {
    let header = format!("╭─ tool call: {tool_name} ");
    let pad = AGENTIC_PANEL_WIDTH.saturating_sub(header.len());
    println!("\n{header}{}", "─".repeat(pad));
    for line in code.lines() {
        println!("│ {line}");
    }
}

fn print_agentic_progress(
    tool_name: &str,
    phase: &mistralrs_core::AgenticToolCallPhase,
    files: &[mistralrs_core::files::File],
) {
    use mistralrs_core::{AgenticToolCallData, AgenticToolCallPhase};

    const GRAY: &str = "\x1b[90m";
    const RESET: &str = "\x1b[0m";

    let _render_guard = AGENTIC_RENDER_LOCK.lock().unwrap();

    match phase {
        AgenticToolCallPhase::Calling(data) => {
            #[cfg(feature = "code-execution")]
            if let AgenticToolCallData::CodeExecution {
                code: Some(code), ..
            } = data
            {
                if take_code_call(&APPROVAL_RENDERED_CODE_CALLS, code) {
                    return;
                }
                remember_code_call(&RENDERED_CODE_CALLS, code);
            }

            let header = format!("╭─ tool call: {} ", tool_name);
            let pad = AGENTIC_PANEL_WIDTH.saturating_sub(header.len());
            println!("\n{header}{}", "─".repeat(pad));
            match data {
                AgenticToolCallData::CodeExecution {
                    code: Some(code), ..
                } => {
                    for line in code.lines() {
                        println!("│ {line}");
                    }
                }
                AgenticToolCallData::WebSearch {
                    query: Some(query), ..
                } => {
                    println!("│ query: {query}");
                }
                AgenticToolCallData::Shell { commands, .. } => {
                    for command in commands {
                        for line in command.lines() {
                            println!("│ {line}");
                        }
                    }
                }
                AgenticToolCallData::Custom { arguments, .. } if !arguments.is_empty() => {
                    println!("│ {arguments}");
                }
                _ => {}
            }
        }
        AgenticToolCallPhase::Complete(data) => {
            match data {
                AgenticToolCallData::CodeExecution {
                    stdout,
                    stderr,
                    exception,
                    images,
                    video_frame_count,
                    working_directory,
                    execution_time_ms,
                    ..
                } => {
                    let timing = execution_time_ms
                        .map(|ms| format!(" ({ms}ms)"))
                        .unwrap_or_default();
                    let status = if exception.is_some() {
                        "error"
                    } else {
                        "result"
                    };
                    let divider = format!("├─ {status}{timing} ");
                    let pad = AGENTIC_PANEL_WIDTH.saturating_sub(divider.len());
                    println!("{divider}{}", "─".repeat(pad));
                    if let Some(dir) = working_directory {
                        println!("│ workdir: {dir}");
                    }
                    println!("│ stdout:");
                    match stdout {
                        Some(s) if !s.trim().is_empty() => {
                            for line in s.trim().lines() {
                                println!("│   {line}");
                            }
                        }
                        _ => {
                            println!("│   {GRAY}<none>{RESET}");
                        }
                    }
                    println!("│ stderr:");
                    match stderr {
                        Some(s) if !s.trim().is_empty() => {
                            for line in s.trim().lines() {
                                println!("│   {line}");
                            }
                        }
                        _ => {
                            println!("│   {GRAY}<none>{RESET}");
                        }
                    }
                    if let Some(exc) = exception {
                        for line in exc.lines() {
                            println!("│ {line}");
                        }
                    }
                    if !images.is_empty() {
                        println!("│ {} image(s) captured", images.len());
                    }
                    if let Some(n) = video_frame_count {
                        println!("│ {} video frame(s) captured", n);
                    }
                    if !files.is_empty() {
                        println!("│ files:");
                        for file in files {
                            println!(
                                "│   {} ({}, {} bytes)",
                                file.name,
                                file.format.as_deref().unwrap_or(""),
                                file.bytes
                            );
                        }
                    }
                }
                AgenticToolCallData::WebSearch {
                    results_count,
                    sources,
                    ..
                } => {
                    let divider = "├─ result ".to_string();
                    let pad = AGENTIC_PANEL_WIDTH.saturating_sub(divider.len());
                    println!("{divider}{}", "─".repeat(pad));
                    if let Some(n) = results_count {
                        println!("│ {n} results found");
                    }
                    if !sources.is_empty() {
                        println!("│ sources:");
                        for source in sources {
                            println!("│   {source}");
                        }
                    }
                }
                AgenticToolCallData::Shell {
                    stdout,
                    stderr,
                    exit_code,
                    status,
                    working_directory,
                    timed_out,
                    ..
                } => {
                    let status = status.as_deref().unwrap_or("result");
                    let divider = format!("├─ {status} ");
                    let pad = AGENTIC_PANEL_WIDTH.saturating_sub(divider.len());
                    println!("{divider}{}", "─".repeat(pad));
                    if let Some(dir) = working_directory {
                        println!("│ workdir: {dir}");
                    }
                    if let Some(code) = exit_code {
                        println!("│ exit: {code}");
                    }
                    if matches!(timed_out, Some(true)) {
                        println!("│ timed out");
                    }
                    println!("│ stdout:");
                    match stdout {
                        Some(s) if !s.trim().is_empty() => {
                            for line in s.trim().lines() {
                                println!("│   {line}");
                            }
                        }
                        _ => {
                            println!("│   {GRAY}<none>{RESET}");
                        }
                    }
                    println!("│ stderr:");
                    match stderr {
                        Some(s) if !s.trim().is_empty() => {
                            for line in s.trim().lines() {
                                println!("│   {line}");
                            }
                        }
                        _ => {
                            println!("│   {GRAY}<none>{RESET}");
                        }
                    }
                }
                AgenticToolCallData::Custom { content, .. } if !content.is_empty() => {
                    let divider = "├─ result ".to_string();
                    let pad = AGENTIC_PANEL_WIDTH.saturating_sub(divider.len());
                    println!("{divider}{}", "─".repeat(pad));
                    for line in content.lines().take(5) {
                        println!("│ {line}");
                    }
                }
                _ => {}
            }
            println!("{}", "╰".to_string() + &"─".repeat(AGENTIC_PANEL_WIDTH));
        }
    }
    io::stdout().flush().unwrap();
}

pub(super) fn cli_agent_approval_callback(
    permission: AgentPermission,
) -> Option<mistralrs_core::AgentToolApprovalCallback> {
    matches!(permission, AgentPermission::Ask).then(agent_approval_callback)
}

pub(super) fn agent_approval_callback() -> mistralrs_core::AgentToolApprovalCallback {
    std::sync::Arc::new(move |approval: &mistralrs_core::AgentToolApproval| {
        let _render_guard = AGENTIC_RENDER_LOCK.lock().unwrap();

        #[cfg(feature = "code-execution")]
        {
            if matches!(approval.tool.kind, AgentToolKind::CodeExecution) {
                if let Some(code) = approval.arguments.get("code").and_then(|v| v.as_str()) {
                    if !take_code_call(&RENDERED_CODE_CALLS, code) {
                        remember_code_call(&APPROVAL_RENDERED_CODE_CALLS, code);
                        print_code_call_panel(&approval.tool.label, code);
                    }
                }
            }
        }

        let divider = "├─ approval ".to_string();
        let pad = AGENTIC_PANEL_WIDTH.saturating_sub(divider.len());
        println!("{divider}{}", "─".repeat(pad));
        println!("│ session: {}", approval.session_id);
        println!("│ tool: {}", approval.tool.label);
        if matches!(approval.tool.kind, AgentToolKind::Shell) {
            if let Some(commands) = approval
                .arguments
                .get("commands")
                .and_then(|v| v.as_array())
            {
                let commands = commands
                    .iter()
                    .filter_map(|v| v.as_str())
                    .collect::<Vec<_>>();
                if !commands.is_empty() {
                    println!("│ commands:");
                    for command in commands {
                        for line in command.lines() {
                            println!("│   {line}");
                        }
                    }
                }
            }
        }
        if let Some(outputs) = approval.arguments.get("outputs").and_then(|v| v.as_array()) {
            let outputs = outputs
                .iter()
                .filter_map(|v| v.as_str())
                .collect::<Vec<_>>();
            if !outputs.is_empty() {
                println!("│ outputs: {}", outputs.join(", "));
            }
        }

        loop {
            print!("│ Approve action? [y]es / [n]o / [a]lways: ");
            let _ = io::Write::flush(&mut io::stdout());

            let mut input = String::new();
            if io::stdin().read_line(&mut input).is_err() {
                return mistralrs_core::AgentToolApprovalDecision::deny(None);
            }
            match input.trim().to_ascii_lowercase().as_str() {
                "y" | "yes" => return mistralrs_core::AgentToolApprovalDecision::approve(),
                "a" | "always" => {
                    return mistralrs_core::AgentToolApprovalDecision::approve_for_session();
                }
                "" | "n" | "no" => {
                    return mistralrs_core::AgentToolApprovalDecision::deny(None);
                }
                _ => println!("│ Please enter y, n, or a."),
            }
        }
    })
}

struct AssistantTurn {
    content: String,
    reasoning: String,
}

impl AssistantTurn {
    fn into_message(self) -> IndexMap<String, Either<String, Vec<IndexMap<String, Value>>>> {
        let mut message = IndexMap::new();
        message.insert("role".to_string(), Either::Left("assistant".to_string()));
        message.insert("content".to_string(), Either::Left(self.content));
        // Thinking models expect their own reasoning back in history (Qwen3.5 preserve_thinking)
        if !self.reasoning.is_empty() {
            message.insert(
                "reasoning_content".to_string(),
                Either::Left(self.reasoning),
            );
        }
        message
    }
}

async fn stream_assistant_response(
    rx: &mut Receiver<Response>,
    start_ttft: Instant,
) -> Result<(AssistantTurn, Option<std::time::Duration>, Option<Usage>), String> {
    let mut assistant_output = String::new();
    let mut assistant_reasoning = String::new();
    let mut first_token_duration = None;
    let mut last_usage = None;
    let mut pending_agentic_files = Vec::new();
    let mut denoising_progress = DenoisingProgress::new();

    const GRAY: &str = "\x1b[90m";
    const RESET: &str = "\x1b[0m";
    let mut was_reasoning = false;

    while let Some(resp) = rx.recv().await {
        match resp {
            Response::Chunk(chunk) => {
                denoising_progress.clear();
                last_usage = chunk.usage.clone();
                let choice = &chunk.choices[0];

                let has_any_content =
                    choice.delta.content.is_some() || choice.delta.reasoning_content.is_some();
                if has_any_content && first_token_duration.is_none() {
                    first_token_duration = Some(Instant::now().duration_since(start_ttft));
                }

                if let Some(ref reasoning) = choice.delta.reasoning_content {
                    assistant_reasoning.push_str(reasoning);
                    print!("{GRAY}{reasoning}{RESET}");
                    io::stdout().flush().unwrap();
                    was_reasoning = true;
                }

                if let Some(ref content) = choice.delta.content {
                    if was_reasoning {
                        println!();
                        was_reasoning = false;
                    }
                    assistant_output.push_str(content);
                    print!("{content}");
                    io::stdout().flush().unwrap();
                }

                if let Some(ref finish_reason) = choice.finish_reason {
                    if was_reasoning {
                        println!();
                    }
                    if matches!(finish_reason.as_str(), "length") {
                        print!("...");
                    }
                    break;
                }
            }
            Response::AgenticToolCallProgress {
                round: _,
                tool_name,
                phase,
            } => {
                denoising_progress.clear();
                let complete = matches!(phase, mistralrs_core::AgenticToolCallPhase::Complete(_));
                print_agentic_progress(&tool_name, &phase, &pending_agentic_files);
                if complete {
                    pending_agentic_files.clear();
                }
            }
            Response::BlockDenoisingProgress(progress) => {
                if progress.index != 0 {
                    denoising_progress.clear();
                    continue;
                }

                denoising_progress.render(&progress);
            }
            Response::File(file) => {
                pending_agentic_files.push(file);
            }
            Response::AgenticToolApprovalRequired { .. } => continue,
            Response::InternalError(e) => {
                denoising_progress.clear();
                return Err(format!("Got an internal error: {e:?}"));
            }
            Response::ModelError(e, resp) => {
                denoising_progress.clear();
                return Err(format!("Got a model error: {e:?}, response: {resp:?}"));
            }
            Response::ValidationError(e) => {
                denoising_progress.clear();
                return Err(format!("Got a validation error: {e:?}"));
            }
            Response::Done(_) => unreachable!(),
            Response::CompletionDone(_) => unreachable!(),
            Response::CompletionModelError(_, _) => unreachable!(),
            Response::CompletionChunk(_) => unreachable!(),
            Response::ImageGeneration(_) => unreachable!(),
            Response::Speech { .. } => unreachable!(),
            Response::Raw { .. } => unreachable!(),
            Response::Embeddings { .. } => unreachable!(),
            Response::Decision { .. } => unreachable!(),
        }
    }
    denoising_progress.clear();

    Ok((
        AssistantTurn {
            content: assistant_output,
            reasoning: assistant_reasoning,
        },
        first_token_duration,
        last_usage,
    ))
}

async fn multimodal_interactive_mode(
    mistralrs: Arc<MistralRs>,
    config: InteractiveConfig,
    agent_approval_callback: Option<mistralrs_core::AgentToolApprovalCallback>,
) {
    let InteractiveConfig {
        do_search,
        do_code_exec,
        do_shell,
        agent_permission,
        enable_thinking,
        reasoning_effort,
        adapter: _,
    } = config;
    let tool_session_id = uuid::Uuid::new_v4().to_string();

    // Capture HTTP/HTTPS URLs and local file paths ending with common image extensions
    let image_regex = Regex::new(IMAGE_REGEX).unwrap();
    let audio_regex = Regex::new(AUDIO_REGEX).unwrap();
    let video_regex = Regex::new(VIDEO_REGEX).unwrap();

    let sender = mistralrs.get_sender(None).unwrap();
    let mut messages: Vec<IndexMap<String, MessageContent>> = Vec::new();
    let mut images = Vec::new();
    let mut audios = Vec::new();
    let mut videos = Vec::new();

    let config = mistralrs.config(None).unwrap();
    let (prefixer, video_sampling) = match &config.category {
        ModelCategory::Multimodal {
            prefixer,
            video_sampling,
        } => (prefixer, *video_sampling),
        _ => {
            panic!("`add_image_message` expects a multimodal model.")
        }
    };

    let mut sampling_params = interactive_sample_parameters(&mistralrs);
    let mut prev_encoder_hits: usize = 0;
    let mut prev_encoder_misses: usize = 0;

    info!("Starting interactive loop with sampling params: {sampling_params:?}");
    println!(
        "{}{VISION_INTERACTIVE_HELP}{COMMAND_COMMANDS}\nSampling: {}\n{}",
        "=".repeat(20),
        format_sampling_params(&sampling_params),
        "=".repeat(20)
    );

    // Set the handler to process exit
    *CTRLC_HANDLER.lock().unwrap() = &exit_handler;

    ctrlc::set_handler(move || CTRLC_HANDLER.lock().unwrap()())
        .expect("Failed to set CTRL-C handler for interactive mode");

    let mut rl = DefaultEditor::new().expect("Failed to open input");
    let _ = rl.load_history(&history_file_path());
    'outer: loop {
        // Set the handler to process exit
        *CTRLC_HANDLER.lock().unwrap() = &exit_handler;

        let prompt = read_line(
            &mut rl,
            &build_prompt(do_search, do_code_exec, do_shell, None),
        );

        let prompt_trimmed = prompt.as_str().trim();
        if prompt_trimmed.is_empty() {
            continue;
        }
        if handle_sampling_command(prompt_trimmed, &mut sampling_params) {
            continue;
        }
        match prompt_trimmed {
            HELP_CMD => {
                println!(
                    "{}{VISION_INTERACTIVE_HELP}{COMMAND_COMMANDS}{}",
                    "=".repeat(20),
                    "=".repeat(20)
                );
                continue;
            }
            EXIT_CMD => {
                break;
            }
            CLEAR_CMD => {
                messages.clear();
                images.clear();
                audios.clear();
                videos.clear();
                info!("Cleared chat history.");
                continue;
            }
            _ if prompt_trimmed.starts_with(SYSTEM_CMD) => {
                let parsed = match &prompt_trimmed.split(SYSTEM_CMD).collect::<Vec<_>>()[..] {
                    &["", a] => a.trim(),
                    _ => {
                        println!("Error: Setting the system command should be done with this format: `{SYSTEM_CMD} This is a system message.`");
                        continue;
                    }
                };
                info!("Set system message to `{parsed}`.");
                let mut user_message: IndexMap<String, MessageContent> = IndexMap::new();
                user_message.insert("role".to_string(), Either::Left("system".to_string()));
                user_message.insert("content".to_string(), Either::Left(parsed.to_string()));
                messages.push(user_message);
                continue;
            }
            _ => {
                let (urls_image, text_without_images) =
                    parse_files_and_message(prompt_trimmed, &image_regex);
                let (urls_audio, text_without_audios) =
                    parse_files_and_message(&text_without_images, &audio_regex);
                let (urls_video, text) =
                    parse_files_and_message(&text_without_audios, &video_regex);
                if !urls_image.is_empty() || !urls_audio.is_empty() || !urls_video.is_empty() {
                    // Load images
                    let mut image_indexes = Vec::new();
                    for url in &urls_image {
                        match util::parse_image_url(url).await {
                            Ok(image) => {
                                info!("Added image at `{url}`");
                                image_indexes.push(images.len());
                                images.push(image);
                            }
                            Err(e) => {
                                error!("Failed to read image from URL/path {}: {}", url, e);
                                continue 'outer;
                            }
                        }
                    }
                    // Load audios and retain earlier turns so multimodal history can be
                    // replayed with stable audio indices and matching payloads.
                    let mut audio_indexes = Vec::new();
                    for url in &urls_audio {
                        match util::parse_audio_url(url).await {
                            Ok(audio) => {
                                info!("Added audio at `{url}`");
                                audio_indexes.push(audios.len());
                                audios.push(audio);
                            }
                            Err(e) => {
                                error!("Failed to read audio from URL/path {}: {}", url, e);
                                continue 'outer;
                            }
                        }
                    }
                    // Load videos
                    let mut video_indexes = Vec::new();
                    for url in &urls_video {
                        match parse_video_url(url, Some(video_sampling)).await {
                            Ok(video) => {
                                info!("Added video at `{url}`");
                                video_indexes.push(videos.len());
                                videos.push(video);
                            }
                            Err(e) => {
                                error!("Failed to read video from URL/path {}: {}", url, e);
                                continue 'outer;
                            }
                        }
                    }
                    // Build mixed content parts
                    let mut content_vec: Vec<IndexMap<String, Value>> = Vec::new();
                    for _ in &urls_image {
                        content_vec.push(IndexMap::from([(
                            "type".to_string(),
                            Value::String("image".to_string()),
                        )]));
                    }
                    for _ in &urls_audio {
                        content_vec.push(IndexMap::from([(
                            "type".to_string(),
                            Value::String("audio".to_string()),
                        )]));
                    }
                    for _ in &urls_video {
                        content_vec.push(IndexMap::from([(
                            "type".to_string(),
                            Value::String("video".to_string()),
                        )]));
                    }
                    // Prefix the text with any media context
                    let mut prefixed_text = text.clone();
                    if !image_indexes.is_empty() {
                        prefixed_text =
                            prefixer.prefix_image(image_indexes.clone(), &prefixed_text);
                    }
                    if !audio_indexes.is_empty() {
                        prefixed_text =
                            prefixer.prefix_audio(audio_indexes.clone(), &prefixed_text);
                    }
                    if !video_indexes.is_empty() {
                        prefixed_text =
                            prefixer.prefix_video(video_indexes.clone(), &prefixed_text);
                    }
                    // Add the final text part
                    content_vec.push(IndexMap::from([
                        ("type".to_string(), Value::String("text".to_string())),
                        ("text".to_string(), Value::String(prefixed_text)),
                    ]));
                    // Push the combined user message
                    let mut user_message: IndexMap<String, MessageContent> = IndexMap::new();
                    user_message.insert("role".to_string(), Either::Left("user".to_string()));
                    user_message.insert("content".to_string(), Either::Right(content_vec));
                    messages.push(user_message);
                } else {
                    // Default: handle as text-only prompt
                    let mut user_message: IndexMap<String, MessageContent> = IndexMap::new();
                    user_message.insert("role".to_string(), Either::Left("user".to_string()));
                    user_message.insert(
                        "content".to_string(),
                        Either::Left(prompt_trimmed.to_string()),
                    );
                    messages.push(user_message);
                }
            }
        }

        // Set the handler to terminate all seqs, so allowing cancelling running
        *CTRLC_HANDLER.lock().unwrap() = &terminate_handler;

        let request_messages = RequestMessage::MultimodalChat {
            images: images.clone(),
            audios: audios.clone(),
            videos: videos.clone(),
            messages: messages.clone(),
            enable_thinking,
            reasoning_effort,
        };

        let (tx, mut rx) = channel(10_000);
        let req = Request::Normal(Box::new(NormalRequest {
            audio_output: None,
            id: mistralrs.next_request_id(),
            queued_at: None,
            messages: request_messages,
            sampling_params: sampling_params.clone(),
            seed: None,
            response: tx,
            return_logprobs: false,
            is_streaming: true,
            constraint: Constraint::None,
            suffix: None,
            tool_choice: None,
            tools: None,
            logits_processors: None,
            return_raw_logits: false,
            web_search_options: do_search.then(WebSearchOptions::default),
            enable_code_execution: do_code_exec,
            enable_shell: do_shell,
            shell_options: None,
            code_execution_permission: None,
            code_execution_approval_notifier: None,
            agent_permission: Some(agent_permission),
            agent_approval_handler: agent_approval_callback
                .clone()
                .map(mistralrs_core::AgentToolApprovalHandler::from_sync),
            agent_approval_notifier: None,
            session_id: if do_code_exec || do_shell {
                Some(tool_session_id.clone())
            } else {
                None
            },
            max_tool_rounds: None,
            tool_dispatch_url: None,
            model_id: None,
            adapter: None,
            truncate_sequence: false,
            files: None,
            input_files: Vec::new(),
        }));
        sender.send(req).await.unwrap();
        let start_ttft = Instant::now();
        let (assistant_output, first_token_duration, last_usage) =
            match stream_assistant_response(&mut rx, start_ttft).await {
                Ok(response) => response,
                Err(e) => {
                    error!("{e}");
                    break 'outer;
                }
            };

        if let Some(last_usage) = last_usage {
            println!();
            println!();
            println!("Stats:");
            if let Some(ttft) = first_token_duration {
                println!("CLI time to first token: {:.2?}s", ttft.as_secs_f32());
            }
            println!(
                "Prompt: {} tokens, {:.2} T/s",
                last_usage.prompt_tokens, last_usage.avg_prompt_tok_per_sec
            );
            println!(
                "Decode: {} tokens, {:.2} T/s",
                last_usage.completion_tokens, last_usage.avg_compl_tok_per_sec
            );
            if let Ok(logger) = mistralrs.get_logger(None) {
                let (prefix_hits, prefix_total) = logger.prefix_cache_stats();
                if prefix_total > 0 {
                    println!(
                        "Prefix cache: {} hits / {} turns",
                        prefix_hits, prefix_total
                    );
                }
                if let Some((hits, misses)) = logger.encoder_cache_stats() {
                    let turn_hits = hits - prev_encoder_hits;
                    let turn_lookups = (hits + misses) - (prev_encoder_hits + prev_encoder_misses);
                    if turn_lookups > 0 {
                        println!("Encoder cache: {}/{} hits", turn_hits, turn_lookups);
                    }
                    prev_encoder_hits = hits;
                    prev_encoder_misses = misses;
                }
            }
            println!("Sampling: {}", format_sampling_params(&sampling_params));
        }
        messages.push(assistant_output.into_message());
        println!();
    }

    rl.save_history(&history_file_path()).unwrap();
}

async fn audio_interactive_mode(
    _mistralrs: Arc<MistralRs>,
    _do_search: bool,
    _do_code_exec: bool,
    _do_shell: bool,
    _agent_permission: AgentPermission,
    _agent_approval_callback: Option<mistralrs_core::AgentToolApprovalCallback>,
    _enable_thinking: Option<bool>,
) {
    error!("Audio models are not supported in `mistralrs run`. Use `mistralrs serve` and the OpenAI-compatible /v1/chat/completions endpoint instead.");
}

async fn diffusion_interactive_mode(
    mistralrs: Arc<MistralRs>,
    do_search: bool,
    do_code_exec: bool,
    do_shell: bool,
    agent_permission: AgentPermission,
    agent_approval_callback: Option<mistralrs_core::AgentToolApprovalCallback>,
) {
    let sender = mistralrs.get_sender(None).unwrap();
    let tool_session_id = uuid::Uuid::new_v4().to_string();

    let diffusion_params = DiffusionGenerationParams::default();

    info!("Starting interactive loop with generation params: {diffusion_params:?}");
    println!(
        "{}{DIFFUSION_INTERACTIVE_HELP}{}",
        "=".repeat(20),
        "=".repeat(20)
    );

    // Set the handler to process exit
    *CTRLC_HANDLER.lock().unwrap() = &exit_handler;

    ctrlc::set_handler(move || CTRLC_HANDLER.lock().unwrap()())
        .expect("Failed to set CTRL-C handler for interactive mode");

    let mut rl = DefaultEditor::new().expect("Failed to open input");
    let _ = rl.load_history(&history_file_path());
    loop {
        // Set the handler to process exit
        *CTRLC_HANDLER.lock().unwrap() = &exit_handler;

        let prompt = read_line(
            &mut rl,
            &build_prompt(do_search, do_code_exec, do_shell, None),
        );

        let prompt = match prompt.as_str().trim() {
            "" => continue,
            HELP_CMD => {
                println!(
                    "{}{DIFFUSION_INTERACTIVE_HELP}{}",
                    "=".repeat(20),
                    "=".repeat(20)
                );
                continue;
            }
            EXIT_CMD => {
                break;
            }
            prompt => prompt.to_string(),
        };

        // Set the handler to terminate all seqs, so allowing cancelling running
        *CTRLC_HANDLER.lock().unwrap() = &terminate_handler;

        let (tx, mut rx) = channel(10_000);
        let req = Request::Normal(Box::new(NormalRequest {
            audio_output: None,
            id: 0,
            queued_at: None,
            messages: RequestMessage::ImageGeneration {
                prompt: prompt.to_string(),
                format: ImageGenerationResponseFormat::Url,
                generation_params: diffusion_params.clone(),
                save_file: None,
            },
            sampling_params: SamplingParams::deterministic(),
            seed: None,
            response: tx,
            return_logprobs: false,
            is_streaming: false,
            suffix: None,
            constraint: Constraint::None,
            tool_choice: None,
            tools: None,
            logits_processors: None,
            return_raw_logits: false,
            web_search_options: do_search.then(WebSearchOptions::default),
            enable_code_execution: do_code_exec,
            enable_shell: do_shell,
            shell_options: None,
            code_execution_permission: None,
            code_execution_approval_notifier: None,
            agent_permission: Some(agent_permission),
            agent_approval_handler: agent_approval_callback
                .clone()
                .map(mistralrs_core::AgentToolApprovalHandler::from_sync),
            agent_approval_notifier: None,
            session_id: if do_code_exec || do_shell {
                Some(tool_session_id.clone())
            } else {
                None
            },
            max_tool_rounds: None,
            tool_dispatch_url: None,
            model_id: None,
            adapter: None,
            truncate_sequence: false,
            files: None,
            input_files: Vec::new(),
        }));

        let start = Instant::now();
        sender.send(req).await.unwrap();

        let ResponseOk::ImageGeneration(response) = rx.recv().await.unwrap().as_result().unwrap()
        else {
            panic!("Got unexpected response type.")
        };
        let end = Instant::now();

        let duration = end.duration_since(start).as_secs_f32();
        let pixels_per_s = (diffusion_params.height * diffusion_params.width) as f32 / duration;

        println!(
            "Image generated can be found at: image is at `{}`. Took {duration:.2}s ({pixels_per_s:.2} pixels/s).",
            response.data[0].url.as_ref().unwrap(),
        );

        println!();
    }

    rl.save_history(&history_file_path()).unwrap();
}

async fn speech_interactive_mode(
    mistralrs: Arc<MistralRs>,
    do_search: bool,
    do_code_exec: bool,
    do_shell: bool,
    agent_permission: AgentPermission,
    agent_approval_callback: Option<mistralrs_core::AgentToolApprovalCallback>,
) {
    let sender = mistralrs.get_sender(None).unwrap();
    let tool_session_id = uuid::Uuid::new_v4().to_string();

    info!("Starting interactive loop for speech");
    println!(
        "{}{SPEECH_INTERACTIVE_HELP}{}",
        "=".repeat(20),
        "=".repeat(20)
    );

    // Set the handler to process exit
    *CTRLC_HANDLER.lock().unwrap() = &exit_handler;

    ctrlc::set_handler(move || CTRLC_HANDLER.lock().unwrap()())
        .expect("Failed to set CTRL-C handler for interactive mode");

    let mut rl = DefaultEditor::new().expect("Failed to open input");
    let _ = rl.load_history(&history_file_path());

    let mut n = 0;
    loop {
        // Set the handler to process exit
        *CTRLC_HANDLER.lock().unwrap() = &exit_handler;

        let prompt = read_line(
            &mut rl,
            &build_prompt(do_search, do_code_exec, do_shell, None),
        );

        let prompt = match prompt.as_str().trim() {
            "" => continue,
            HELP_CMD => {
                println!(
                    "{}{SPEECH_INTERACTIVE_HELP}{}",
                    "=".repeat(20),
                    "=".repeat(20)
                );
                continue;
            }
            EXIT_CMD => {
                break;
            }
            prompt => prompt.to_string(),
        };

        // Set the handler to terminate all seqs, so allowing cancelling running
        *CTRLC_HANDLER.lock().unwrap() = &terminate_handler;

        let (tx, mut rx) = channel(10_000);
        let req = Request::Normal(Box::new(NormalRequest {
            audio_output: None,
            id: 0,
            queued_at: None,
            messages: RequestMessage::SpeechGeneration {
                prompt: prompt.to_string(),
            },
            sampling_params: SamplingParams::deterministic(),
            seed: None,
            response: tx,
            return_logprobs: false,
            is_streaming: false,
            suffix: None,
            constraint: Constraint::None,
            tool_choice: None,
            tools: None,
            logits_processors: None,
            return_raw_logits: false,
            web_search_options: do_search.then(WebSearchOptions::default),
            enable_code_execution: do_code_exec,
            enable_shell: do_shell,
            shell_options: None,
            code_execution_permission: None,
            code_execution_approval_notifier: None,
            agent_permission: Some(agent_permission),
            agent_approval_handler: agent_approval_callback
                .clone()
                .map(mistralrs_core::AgentToolApprovalHandler::from_sync),
            agent_approval_notifier: None,
            session_id: if do_code_exec || do_shell {
                Some(tool_session_id.clone())
            } else {
                None
            },
            max_tool_rounds: None,
            tool_dispatch_url: None,
            model_id: None,
            adapter: None,
            truncate_sequence: false,
            files: None,
            input_files: Vec::new(),
        }));

        let start = Instant::now();
        sender.send(req).await.unwrap();

        let ResponseOk::Speech {
            pcm,
            rate,
            channels,
        } = rx.recv().await.unwrap().as_result().unwrap()
        else {
            panic!("Got unexpected response type.")
        };
        let end = Instant::now();

        let out_file = format!("speech-{n}.wav");
        let mut output = std::fs::File::create(&out_file).unwrap();
        speech_utils::write_pcm_as_wav(&mut output, &pcm, rate as u32, channels as u16).unwrap();

        let duration = end.duration_since(start).as_secs_f32();
        println!("Speech generated can be found at `{out_file}`. Took {duration:.2}s.");

        n += 1;

        println!();
    }

    rl.save_history(&history_file_path()).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_commands_require_a_complete_command_name() {
        let mut params = interactive_fallback_sample_parameters();
        for prompt in ["/temperature-map 1", "/topk.txt 7", "/topprefix 0.2"] {
            assert!(!handle_sampling_command(prompt, &mut params));
        }
        assert_eq!(params.top_k, Some(INTERACTIVE_FALLBACK_TOP_K));
    }

    #[test]
    fn sampling_commands_accept_whitespace_separators() {
        let mut params = interactive_fallback_sample_parameters();
        assert!(handle_sampling_command("/topk\t7", &mut params));
        assert_eq!(params.top_k, Some(7));
        assert!(handle_sampling_command("/topp  0.25", &mut params));
        assert_eq!(params.top_p, Some(0.25));
        assert!(handle_sampling_command("/temperature", &mut params));
        assert_eq!(params.temperature, Some(INTERACTIVE_FALLBACK_TEMPERATURE));
    }

    #[test]
    fn interactive_fallback_uses_broad_sampling_defaults() {
        let params = interactive_fallback_sample_parameters();
        assert_eq!(params.temperature, Some(INTERACTIVE_FALLBACK_TEMPERATURE));
        assert_eq!(params.top_k, Some(INTERACTIVE_FALLBACK_TOP_K));
        assert_eq!(params.top_p, Some(INTERACTIVE_FALLBACK_TOP_P));
        assert_eq!(params.min_p, Some(INTERACTIVE_FALLBACK_MIN_P));
    }

    #[test]
    fn parse_files_and_message_trims_trailing_punctuation() {
        let regex = Regex::new(IMAGE_REGEX).unwrap();
        let input = "Look at this https://example.com/test.png.";
        let (urls, text) = parse_files_and_message(input, &regex);
        assert_eq!(urls, vec!["https://example.com/test.png"]);
        assert_eq!(text, "Look at this .");
    }

    #[test]
    fn adapter_command_can_select_reserved_aliases() {
        assert_eq!(
            parse_adapter_command("/adapter use none"),
            Some(AdapterCommand::Select("none"))
        );
        assert_eq!(
            parse_adapter_command("/adapter use list"),
            Some(AdapterCommand::Select("list"))
        );
        assert_eq!(
            parse_adapter_command("/adapter none"),
            Some(AdapterCommand::Base)
        );
    }
}
