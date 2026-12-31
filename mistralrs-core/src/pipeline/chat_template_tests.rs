use std::collections::HashMap;

use either::Either;
use indexmap::IndexMap;
use serde_json::Value;

use super::{
    apply_chat_template_to, calculate_eos_tokens, preprocess_gemma4_tool_messages,
    template_tool_call_format, ChatTemplate, ChatTemplateValue, GenerationConfig, ReasoningEffort,
};
use crate::{
    tools::ToolCallFormat, Function, MessageContent, Tool, ToolType, DEFAULT_ENABLE_THINKING,
};
use tokenizers::Tokenizer;

fn user_text_message(text: &str) -> IndexMap<String, MessageContent> {
    IndexMap::from([
        ("role".to_string(), Either::Left("user".to_string())),
        ("content".to_string(), Either::Left(text.to_string())),
    ])
}

#[test]
fn generation_config_token_ids_must_fit_the_tokenizer_vocabulary() {
    let valid: GenerationConfig = serde_json::from_value(serde_json::json!({
        "bos_token_id": 0,
        "eos_token_id": [1, 2],
        "suppress_tokens": [3]
    }))
    .unwrap();
    assert!(valid.validate_token_ids(4).is_ok());

    let invalid: GenerationConfig = serde_json::from_value(serde_json::json!({
        "eos_token_id": [1, 4]
    }))
    .unwrap();
    assert!(invalid.validate_token_ids(4).is_err());
}

#[test]
fn intentional_template_rejections_keep_validation_identity() {
    let template = ChatTemplateValue(Either::Left(
        "{{ raise_exception('messages must alternate') }}".to_string(),
    ));
    let error = apply_chat_template_to(
        vec![user_text_message("hello")],
        false,
        None,
        None,
        &template,
        None,
        None,
        None,
        Vec::new(),
    )
    .unwrap_err();

    assert!(super::is_chat_template_request_error(&error));
}

#[test]
fn tools_require_a_compatible_template() {
    let template = ChatTemplateValue(Either::Right(vec![HashMap::from([
        ("name".to_string(), "default".to_string()),
        ("template".to_string(), "{{ messages }}".to_string()),
    ])]));
    let tool = Tool {
        tp: ToolType::Function,
        function: Function {
            name: "lookup".to_string(),
            description: None,
            parameters: None,
            strict: None,
        },
    };
    let error = apply_chat_template_to(
        vec![user_text_message("hello")],
        false,
        None,
        None,
        &template,
        None,
        None,
        None,
        vec![tool],
    )
    .unwrap_err();

    assert!(super::is_chat_template_request_error(&error));
}

#[test]
fn detects_tool_call_format_from_template() {
    let cases = [
        (
            "<|tool_call>call:name{}<tool_call|>",
            ToolCallFormat::Gemma4,
        ),
        (
            "<|tool_call_start|>[name()]<|tool_call_end|>",
            ToolCallFormat::Liquid,
        ),
        ("<|python_tag|>{{ tool }}", ToolCallFormat::Llama),
        ("[TOOL_CALLS]{{ tool_calls }}", ToolCallFormat::MistralNemo),
        (
            "<tool_calls>{{ tool_calls }}</tool_calls>",
            ToolCallFormat::Hunyuan,
        ),
        ("<｜tool▁call▁begin｜>function", ToolCallFormat::DeepSeek),
        ("<tool_call>{{ tool }}</tool_call>", ToolCallFormat::Qwen),
        (
            r#"<function name="x"><param name="y">z</param></function>"#,
            ToolCallFormat::MiniCpm5,
        ),
        (
            "<tool_call>name<arg_key>key</arg_key><arg_value>value</arg_value></tool_call>",
            ToolCallFormat::Flint,
        ),
        (
            "<|start|>assistant<|channel|>commentary<|message|>",
            ToolCallFormat::Harmony,
        ),
        (
            "<|start|>assistant to=tool<|message|><atem:function_calls><atem:invoke",
            ToolCallFormat::Atem,
        ),
    ];

    for (template, expected) in cases {
        assert_eq!(template_tool_call_format(template), Some(expected));
    }
}

#[test]
fn muse_channel_tokens_are_not_alternate_eos() {
    use ahash::AHashMap;
    use tokenizers::models::wordlevel::WordLevel;

    let vocab = [
        ("<unk>".to_string(), 0),
        ("<|eot|>".to_string(), 1),
        ("<|start|>".to_string(), 2),
        ("<|message|>".to_string(), 3),
    ]
    .into_iter()
    .collect::<AHashMap<_, _>>();
    let tokenizer = Tokenizer::new(
        WordLevel::builder()
            .vocab(vocab)
            .unk_token("<unk>".to_string())
            .build()
            .unwrap(),
    );
    let template: ChatTemplate = serde_json::from_value(serde_json::json!({
        "eos_token": "<|eot|>",
        "chat_template": "<|start|>assistant to=user<|message|>"
    }))
    .unwrap();

    assert_eq!(calculate_eos_tokens(&template, None, &tokenizer), vec![1]);
}

#[test]
fn atem_template_receives_xhigh_reasoning_strength_and_mapping_arguments() {
    let template = ChatTemplateValue(Either::Left(
        "{{ reasoning_strength }}:{{ messages[0]['tool_calls'][0]['function']['arguments']['city'] }}<atem:function_calls><atem:invoke"
            .to_string(),
    ));
    let messages = vec![assistant_message_with_tool_calls()];

    let rendered = apply_chat_template_to(
        messages,
        false,
        None,
        Some(ReasoningEffort::XHigh),
        &template,
        None,
        None,
        None,
        Vec::new(),
    )
    .unwrap();

    assert!(rendered.starts_with("xhigh:Boston"));
}

#[test]
fn atem_template_uses_its_default_reasoning_strength() {
    let template = ChatTemplateValue(Either::Left(
        "{% set value = reasoning_strength if reasoning_strength is defined and reasoning_strength else 'high' %}{{ value }}<atem:function_calls><atem:invoke"
            .to_string(),
    ));

    let rendered = apply_chat_template_to(
        vec![user_text_message("hello")],
        false,
        None,
        None,
        &template,
        None,
        None,
        None,
        Vec::new(),
    )
    .unwrap();

    assert!(rendered.starts_with("high"));
}

#[test]
fn atem_template_accepts_inline_conditionals_in_namespace_arguments() {
    let template = ChatTemplateValue(Either::Left(
        "{% set tcid = '' %}{% set rns = namespace(name=tcid if tcid else '') %}{{ rns.name }}<atem:function_calls><atem:invoke"
            .to_string(),
    ));

    let rendered = apply_chat_template_to(
        vec![user_text_message("hello")],
        false,
        None,
        None,
        &template,
        None,
        None,
        None,
        Vec::new(),
    )
    .unwrap();

    assert_eq!(rendered, "<atem:function_calls><atem:invoke");
}

#[test]
fn unspecified_thinking_enables_template_thinking() {
    let template = ChatTemplateValue(Either::Left(
        "{% if enable_thinking is defined and enable_thinking %}<|think|>{% endif %}{{ bos_token }}{{ messages[0]['content'] }}".to_string(),
    ));
    let messages = vec![user_text_message("hello")];

    let rendered = apply_chat_template_to(
        messages,
        false,
        None,
        None,
        &template,
        Some("<bos>".to_string()),
        None,
        None,
        vec![],
    )
    .unwrap();
    let enabled = apply_chat_template_to(
        vec![user_text_message("hello")],
        false,
        Some(true),
        None,
        &template,
        Some("<bos>".to_string()),
        None,
        None,
        vec![],
    )
    .unwrap();

    const { assert!(DEFAULT_ENABLE_THINKING) };
    assert_eq!(rendered, "<|think|><bos>hello");
    assert_eq!(rendered, enabled);
}

#[test]
fn unspecified_effort_is_undefined_in_templates() {
    let template = ChatTemplateValue(Either::Left(
        "{% if reasoning_effort is defined %}effort{% else %}no-effort{% endif %}:{% if reasoning_strength is defined %}strength{% else %}no-strength{% endif %}:{% if enable_thinking %}enabled{% else %}disabled{% endif %}"
            .to_string(),
    ));

    let rendered = apply_chat_template_to(
        vec![user_text_message("hello")],
        false,
        None,
        None,
        &template,
        None,
        None,
        None,
        vec![],
    )
    .unwrap();

    assert_eq!(rendered, "no-effort:no-strength:enabled");
}

#[test]
fn explicit_effort_sets_both_template_names_and_toggle() {
    let template = ChatTemplateValue(Either::Left(
        "{{ reasoning_effort }}:{{ reasoning_strength }}:{% if enable_thinking %}enabled{% else %}disabled{% endif %}"
            .to_string(),
    ));

    let xhigh = apply_chat_template_to(
        vec![user_text_message("hello")],
        false,
        None,
        Some(ReasoningEffort::XHigh),
        &template,
        None,
        None,
        None,
        vec![],
    )
    .unwrap();
    let off = apply_chat_template_to(
        vec![user_text_message("hello")],
        false,
        None,
        Some(ReasoningEffort::Off),
        &template,
        None,
        None,
        None,
        vec![],
    )
    .unwrap();

    assert_eq!(xhigh, "xhigh:xhigh:enabled");
    assert_eq!(off, "off:off:disabled");
}

#[test]
fn inkling_template_renders_disabled_thinking_as_zero_effort() {
    let template = ChatTemplateValue(Either::Left(
        concat!(
            r#"{%- set effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99} -%}"#,
            r#"{%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}"#,
            r#"{%- if eff is string -%}{%- set key = eff | trim -%}"#,
            r#"{%- if key not in effort_map -%}{{- raise_exception("Unknown reasoning_effort: " ~ eff) -}}{%- endif -%}"#,
            r#"{%- set num = effort_map[key] -%}{%- else -%}{%- set num = eff | float -%}{%- endif -%}"#,
            r#"{{- "Thinking effort level: " -}}{%- if num == 0.0 -%}0{%- else -%}{{ num }}{%- endif -%}"#,
            r#"{#- <|content_invoke_tool_json|> -#}"#,
        )
        .to_string(),
    ));
    let render = |enable_thinking, effort| {
        apply_chat_template_to(
            vec![user_text_message("hello")],
            true,
            enable_thinking,
            effort,
            &template,
            None,
            None,
            None,
            vec![],
        )
        .unwrap()
    };

    assert_eq!(
        render(None, Some(ReasoningEffort::Off)),
        "Thinking effort level: 0"
    );
    assert_eq!(render(Some(false), None), "Thinking effort level: 0");
    assert_eq!(render(None, None), "Thinking effort level: 0.9");
    assert_eq!(
        render(None, Some(ReasoningEffort::Low)),
        "Thinking effort level: 0.2"
    );
}

#[test]
fn minimal_reasoning_effort_is_inkling_only() {
    let render = |template: &str| {
        apply_chat_template_to(
            vec![user_text_message("hello")],
            true,
            None,
            Some(ReasoningEffort::Minimal),
            &ChatTemplateValue(Either::Left(template.to_string())),
            None,
            None,
            None,
            vec![],
        )
    };

    assert_eq!(
        render(concat!(
            r#"{%- set effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2} -%}"#,
            r#"{{- "Thinking effort level: " ~ effort_map[reasoning_effort] -}}"#,
            r#"{#- <|content_invoke_tool_json|> -#}"#,
        ))
        .unwrap(),
        "Thinking effort level: 0.1"
    );
    let error = render("{{ reasoning_effort }}").unwrap_err();
    assert!(super::is_chat_template_request_error(&error));
    assert_eq!(
        error.to_string(),
        "reasoning effort `minimal` is not supported by this model's chat template"
    );
}

#[test]
fn generation_config_exposes_sampling_defaults() {
    let config: GenerationConfig = serde_json::from_str(
        r#"{
            "do_sample": true,
            "temperature": 1.0,
            "top_k": 32,
            "top_p": 0.9,
            "min_p": 0.05,
            "repetition_penalty": 1.1,
            "max_new_tokens": 512,
            "suppress_tokens": [258882, 258883]
        }"#,
    )
    .unwrap();

    let defaults = config.generation_defaults().unwrap();
    assert_eq!(defaults.do_sample, Some(true));
    assert_eq!(defaults.temperature, Some(1.0));
    assert_eq!(defaults.top_k, Some(32));
    assert_eq!(defaults.top_p, Some(0.9));
    assert_eq!(defaults.min_p, Some(0.05));
    assert_eq!(defaults.repetition_penalty, Some(1.1));
    assert_eq!(defaults.max_new_tokens, Some(512));
    assert_eq!(defaults.suppress_tokens, Some(vec![258882, 258883]));
}

fn assistant_message_with_tool_calls() -> IndexMap<String, MessageContent> {
    let mut tc_map = IndexMap::new();
    tc_map.insert("id".to_string(), Value::String("call-1".to_string()));
    tc_map.insert("type".to_string(), Value::String("function".to_string()));
    let mut func = serde_json::Map::new();
    func.insert("name".to_string(), Value::String("get_weather".to_string()));
    func.insert(
        "arguments".to_string(),
        Value::String(r#"{"city":"Boston"}"#.to_string()),
    );
    tc_map.insert("function".to_string(), Value::Object(func));

    IndexMap::from([
        ("role".to_string(), Either::Left("assistant".to_string())),
        (
            "content".to_string(),
            Either::Left(
                r#"{"name":"get_weather","arguments":"{\"city\":\"Boston\"}"}"#.to_string(),
            ),
        ),
        ("tool_calls".to_string(), Either::Right(vec![tc_map])),
    ])
}

fn tool_result_message(name: &str, content: &str) -> IndexMap<String, MessageContent> {
    IndexMap::from([
        ("role".to_string(), Either::Left("tool".to_string())),
        ("name".to_string(), Either::Left(name.to_string())),
        ("content".to_string(), Either::Left(content.to_string())),
    ])
}

#[test]
fn flint_reference_template_preserves_reasoning_and_tool_history() {
    let template = ChatTemplateValue(Either::Left(
        include_str!("../../../chat_templates/flint.jinja").to_string(),
    ));
    let mut system = user_text_message("Follow the instructions.");
    system.insert("role".to_string(), Either::Left("system".to_string()));
    let mut developer = user_text_message("Use tools.");
    developer.insert("role".to_string(), Either::Left("developer".to_string()));
    let mut assistant = assistant_message_with_tool_calls();
    assistant.insert("content".to_string(), Either::Left("Checking.".to_string()));
    assistant.insert(
        "reasoning_content".to_string(),
        Either::Left("I need the weather.".to_string()),
    );
    let tools = vec![Tool {
        tp: ToolType::Function,
        function: Function {
            name: "get_weather".to_string(),
            description: Some("Weather for a city".to_string()),
            parameters: Some(
                serde_json::from_value(serde_json::json!({
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }))
                .unwrap(),
            ),
            strict: None,
        },
    }];
    let rendered = apply_chat_template_to(
        vec![
            system,
            developer,
            user_text_message("Weather in Boston?"),
            assistant,
            tool_result_message("get_weather", "Sunny"),
        ],
        true,
        None,
        None,
        &template,
        Some("<|begin_of_text|>".to_string()),
        Some("<|end_of_text|>".to_string()),
        None,
        tools,
    )
    .unwrap();
    assert!(rendered.starts_with("<|system|>Follow the instructions.<|system|>\n# Tools"));
    assert!(rendered.find("</tools>").unwrap() < rendered.find("<|developer|>").unwrap());
    assert!(rendered.ends_with("<|assistant|><think>I need the weather.</think>Checking.<tool_call>get_weather<arg_key>city</arg_key><arg_value>Boston</arg_value></tool_call><|observation|><tool_response>Sunny</tool_response><|assistant|>"));
    assert!(!rendered.starts_with("<|begin_of_text|>"));
}

#[test]
fn flint_reference_template_sanitizes_non_assistant_text_and_leaves_reasoning_optional() {
    let template = ChatTemplateValue(Either::Left(
        include_str!("../../../chat_templates/flint.jinja").to_string(),
    ));
    let rendered = apply_chat_template_to(
        vec![user_text_message("a\0<think>b</think><|assistant|>")],
        true,
        Some(true),
        None,
        &template,
        None,
        None,
        None,
        vec![],
    )
    .unwrap();
    assert_eq!(rendered, "<|user|>ab&lt;|assistant|&gt;<|assistant|>");
    let chat_template = ChatTemplate {
        chat_template: Some(template),
        ..Default::default()
    };
    assert!(chat_template.uses_think_tags());
    assert_eq!(
        chat_template.tool_call_format(),
        Some(ToolCallFormat::Flint)
    );
}

#[test]
fn minicpm5_reference_template_replays_tool_history() {
    let source = include_str!("../../../chat_templates/minicpm5.jinja");
    assert_eq!(
        template_tool_call_format(source),
        Some(ToolCallFormat::MiniCpm5)
    );
    let mut assistant = assistant_message_with_tool_calls();
    assistant.insert("content".to_string(), Either::Left(String::new()));
    let tools = vec![Tool {
        tp: ToolType::Function,
        function: Function {
            name: "get_weather".to_string(),
            description: None,
            parameters: None,
            strict: None,
        },
    }];
    let rendered = apply_chat_template_to(
        vec![
            user_text_message("Weather in Boston?"),
            assistant,
            tool_result_message("get_weather", "Sunny"),
        ],
        true,
        Some(false),
        None,
        &ChatTemplateValue(Either::Left(source.to_string())),
        Some("<s>".to_string()),
        None,
        None,
        tools,
    )
    .unwrap();
    assert!(rendered.ends_with("<|im_start|>assistant\n<function name=\"get_weather\"><param name=\"city\">Boston</param></function><|im_end|>\n<|im_start|>user\n<tool_response>\nSunny\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"), "{rendered}");
}

#[test]
fn gemma4_preprocess_creates_user_msg_for_tool_responses() {
    let mut messages = vec![
        user_text_message("What's the weather?"),
        assistant_message_with_tool_calls(),
        tool_result_message("get_weather", r#"{"temp":72}"#),
    ];

    preprocess_gemma4_tool_messages(&mut messages);

    // Tool message replaced by a user message with tool_responses
    assert_eq!(messages.len(), 3);
    // Assistant message should NOT have tool_responses
    assert!(!messages[1].contains_key("tool_responses"));
    // Content should be cleared (had tool_calls)
    let content = messages[1].get("content").unwrap();
    assert_eq!(content, &Either::Left(String::new()));
    // New user message should have tool_responses
    let role = messages[2].get("role").unwrap();
    assert_eq!(role, &Either::Left("user".to_string()));
    assert!(messages[2].contains_key("tool_responses"));
}

#[test]
fn gemma4_preprocess_tool_response_has_correct_structure() {
    let mut messages = vec![
        user_text_message("hi"),
        assistant_message_with_tool_calls(),
        tool_result_message("get_weather", r#"{"temp":72}"#),
    ];

    preprocess_gemma4_tool_messages(&mut messages);

    let tool_responses = match messages[2].get("tool_responses").unwrap() {
        Either::Right(v) => v,
        _ => panic!("Expected Either::Right"),
    };
    assert_eq!(tool_responses.len(), 1);
    assert_eq!(tool_responses[0]["name"], "get_weather");
    // Content was valid JSON → parsed into a Value, not a string
    assert_eq!(tool_responses[0]["response"]["temp"], 72);
}

#[test]
fn detects_templates_that_walk_tool_call_arguments() {
    assert!(super::iterates_tool_call_arguments(
        "{%- for k, v in tool_call.arguments|items %}"
    ));
    assert!(super::iterates_tool_call_arguments(
        "{%- for k, v in tool_call.arguments | items %}"
    ));
    assert!(super::iterates_tool_call_arguments(
        "{% for k, v in tool_call.arguments.items() %}"
    ));
    assert!(!super::iterates_tool_call_arguments(
        "{{ tool_call.arguments | tojson }}"
    ));
}

#[test]
fn parse_tool_call_arguments_converts_json_string_to_object() {
    let mut messages = vec![
        user_text_message("call something"),
        assistant_message_with_tool_calls(),
    ];
    // Before: arguments is a JSON string
    if let Some(Either::Right(ref tcs)) = messages[1].get("tool_calls") {
        let func = tcs[0].get("function").unwrap();
        assert!(func.get("arguments").unwrap().is_string());
    }

    super::parse_tool_call_arguments(&mut messages);

    // After: arguments should be a parsed object
    if let Some(Either::Right(ref tcs)) = messages[1].get("tool_calls") {
        let func = tcs[0].get("function").unwrap();
        let args = func.get("arguments").unwrap();
        assert!(args.is_object(), "arguments should be parsed to object");
        assert_eq!(args.get("city").unwrap(), "Boston");
    } else {
        panic!("expected tool_calls");
    }
}

#[test]
fn gemma4_preprocess_multiple_tool_messages() {
    let mut messages = vec![
        user_text_message("hi"),
        assistant_message_with_tool_calls(),
        tool_result_message("get_weather", r#"{"temp":72}"#),
        tool_result_message("get_forecast", "sunny"),
    ];

    preprocess_gemma4_tool_messages(&mut messages);

    // assistant + one user msg replaces the two tool msgs
    assert_eq!(messages.len(), 3);
    let tool_responses = match messages[2].get("tool_responses").unwrap() {
        Either::Right(v) => v,
        _ => panic!("Expected Either::Right"),
    };
    assert_eq!(tool_responses.len(), 2);
    assert_eq!(tool_responses[0]["name"], "get_weather");
    assert_eq!(tool_responses[1]["name"], "get_forecast");
    // Non-JSON content falls back to string
    assert_eq!(tool_responses[1]["response"], "sunny");
}

#[test]
fn gemma4_preprocess_no_tool_messages_is_noop() {
    let mut messages = vec![
        user_text_message("hello"),
        IndexMap::from([
            ("role".to_string(), Either::Left("assistant".to_string())),
            ("content".to_string(), Either::Left("hi there".to_string())),
        ]),
    ];
    let original_len = messages.len();

    preprocess_gemma4_tool_messages(&mut messages);

    assert_eq!(messages.len(), original_len);
}

#[test]
fn gemma4_preprocess_tool_without_name_defaults_to_unknown() {
    let mut messages = vec![
        user_text_message("hi"),
        assistant_message_with_tool_calls(),
        // Tool message without "name" field
        IndexMap::from([
            ("role".to_string(), Either::Left("tool".to_string())),
            ("content".to_string(), Either::Left("result".to_string())),
        ]),
    ];

    preprocess_gemma4_tool_messages(&mut messages);

    let tool_responses = match messages[2].get("tool_responses").unwrap() {
        Either::Right(v) => v,
        _ => panic!("Expected Either::Right"),
    };
    assert_eq!(tool_responses[0]["name"], "unknown");
}

#[test]
fn generation_config_keeps_omitted_sampling_fields_unset() {
    let config: GenerationConfig = serde_json::from_str(
        r#"{
            "do_sample": true,
            "temperature": 1.0
        }"#,
    )
    .unwrap();

    let defaults = config.generation_defaults().unwrap();
    assert_eq!(defaults.do_sample, Some(true));
    assert_eq!(defaults.temperature, Some(1.0));
    assert_eq!(defaults.top_k, None);
    assert_eq!(defaults.top_p, None);
    assert_eq!(defaults.repetition_penalty, None);
    assert_eq!(defaults.max_new_tokens, None);
    assert_eq!(defaults.max_length, None);
    assert_eq!(defaults.suppress_tokens, None);
}
