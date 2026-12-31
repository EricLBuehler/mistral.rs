use super::{extract_model_specific_message, ToolCallFormat, ToolFormatParser, PARSERS};
use crate::tools::{CalledFunctionParameters, ToolCallResponse, ToolCallingMatcher, ToolChoice};

const ESCAPED: &str = r"\u00e9\ud83d\ude00";
const DECODED: &str = "\u{e9}\u{1f600}";
const MIXED: &str =
    "caf\u{e9} e\u{301} \u{4e2d} \u{639}\u{631}\u{628} \u{1f469}\u{200d}\u{1f4bb} \u{fffd}";
const COLLISION_BASES: [u32; 3] = [0x400, 0x4e00, 0x1f600];
const DELIMITERS: &[u8] = br#"()[]{}<>,:='"\|/"#;
const BRACKET_LIMIT: usize = 50;
const KEY_LIMIT: usize = 80;

#[derive(Clone, Copy, Debug)]
enum Syntax {
    Json,
    Quoted,
    Raw,
    Bare,
}

fn templates(format: ToolCallFormat) -> &'static [(Syntax, &'static str)] {
    use Syntax::*;
    match format {
        ToolCallFormat::Atem => &[(Raw, concat!(
            " to=echo<|message|><atem:function_calls><atem:invoke name=\"echo\">",
            "<atem:parameter name=\"v\">@</atem:parameter></atem:invoke></atem:function_calls><|eot|>"
        ))],
        ToolCallFormat::Inkling => &[(Json, concat!(
            "<|message_model|>echo<|content_invoke_tool_json|>",
            r#"{"name":"echo","args":{"v":@}}<|end_message|>"#
        ))],
        ToolCallFormat::Gemma4 => &[(Raw, r#"<|tool_call>call:echo{v:<|"|>@<|"|>}<tool_call|>"#)],
        ToolCallFormat::Liquid => &[
            (Quoted, r#"<|tool_call_start|>[echo(v=@)]<|tool_call_end|>"#),
            (Bare, "<|tool_call_start|>[echo(v=@)]<|tool_call_end|>"),
        ],
        ToolCallFormat::Llama => &[(Json, r#"<|python_tag|>{"name":"echo","parameters":{"v":@}}"#)],
        ToolCallFormat::Flint => &[(Raw, "<tool_call>echo<arg_key>v</arg_key><arg_value>@</arg_value></tool_call>")],
        ToolCallFormat::Qwen => &[
            (Json, r#"<tool_call>{"name":"echo","arguments":{"v":@}}</tool_call>"#),
            (Raw, "<tool_call><function=echo><parameter=v>@</parameter></function></tool_call>"),
        ],
        ToolCallFormat::Hunyuan => &[(Json, r#"<tool_calls>[{"name":"echo","arguments":{"v":@}}]</tool_calls>"#)],
        ToolCallFormat::MistralNemo => &[(Json, r#"[TOOL_CALLS][{"name":"echo","arguments":{"v":@}}]"#)],
        ToolCallFormat::DeepSeek => &[(Json, concat!(
            "<\u{ff5c}tool\u{2581}call\u{2581}begin\u{ff5c}>function<\u{ff5c}tool\u{2581}sep\u{ff5c}>echo\n```json\n",
            r#"{"v":@}"#,
            "\n```<\u{ff5c}tool\u{2581}call\u{2581}end\u{ff5c}>"
        ))],
        ToolCallFormat::Harmony => unreachable!("Harmony uses a separate token parser"),
    }
}

fn assert_call(json: &str, expected: &str, message: &str) {
    let call = if json.starts_with('[') {
        let [call]: [CalledFunctionParameters; 1] = serde_json::from_str(json).unwrap();
        call
    } else {
        serde_json::from_str(json).unwrap()
    };
    assert_eq!(call.name, "echo", "{message}");
    assert_eq!(
        call.parameters,
        serde_json::json!({"v": expected}),
        "{message}"
    );
}

fn assert_response(calls: &[ToolCallResponse], expected: &str, context: &str) {
    assert_eq!(calls.len(), 1, "{context}");
    assert_eq!(calls[0].function.name, "echo", "{context}");
    let args: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
    assert_eq!(args, serde_json::json!({"v": expected}), "{context}");
}

fn check_call(
    parser: &dyn ToolFormatParser,
    matcher: &ToolCallingMatcher,
    message: &str,
    value: &str,
) {
    let direct = parser
        .parse(message)
        .unwrap_or_else(|err| panic!("{message}: {err}"))
        .unwrap_or_else(|| panic!("no match for {message}"));
    assert_call(&direct, value, message);
    let calls = matcher
        .get_call(message)
        .unwrap_or_else(|err| panic!("{message}: {err}"));
    assert_response(&calls, value, message);
}

fn render(syntax: Syntax, template: &str, value: &str) -> String {
    match syntax {
        Syntax::Json | Syntax::Quoted => {
            template.replace('@', &serde_json::to_string(value).unwrap())
        }
        Syntax::Raw | Syntax::Bare => template.replace('@', value),
    }
}

#[test]
fn preserves_unicode_arguments() {
    let matcher = ToolCallingMatcher::new(ToolChoice::Auto, None).unwrap();
    let mut values = vec![
        "ascii".to_owned(),
        MIXED.to_owned(),
        "a\u{a0}\u{200b}\u{3000}b".to_owned(),
        "a\u{7f}\u{80}\u{7ff}\u{800}\u{d7ff}\u{e000}\u{ffff}\u{10000}\u{10ffff}b".to_owned(),
    ];
    for base in COLLISION_BASES {
        for &byte in DELIMITERS {
            values.push(char::from_u32(base + u32::from(byte)).unwrap().to_string());
        }
    }
    for parser in PARSERS.iter() {
        for &(syntax, template) in templates(parser.format()) {
            let check = |value: &str| {
                check_call(
                    parser.as_ref(),
                    &matcher,
                    &render(syntax, template, value),
                    value,
                );
            };
            for value in &values {
                check(value);
            }
            if !matches!(syntax, Syntax::Bare) {
                for value in ["\u{a0}ab\u{3000}", "a\u{e9}\"\\\n\u{4e2d}", r"\u00e9"] {
                    check(value);
                }
            }
        }
    }
}

#[test]
fn preserves_text_before_tool_calls() {
    for parser in PARSERS.iter() {
        if matches!(
            parser.format(),
            ToolCallFormat::Atem | ToolCallFormat::Inkling
        ) {
            continue;
        }
        for &(syntax, template) in templates(parser.format()) {
            let message = format!("{MIXED}{}", render(syntax, template, MIXED));
            let (json, content) = extract_model_specific_message(&message)
                .unwrap()
                .unwrap_or_else(|| panic!("{message}"));
            assert_eq!(content, MIXED, "{message}");
            assert_call(&json, MIXED, &message);
        }
    }
}

#[test]
fn json_formats_decode_unicode_escapes() {
    let matcher = ToolCallingMatcher::new(ToolChoice::Auto, None).unwrap();
    for parser in PARSERS.iter() {
        for &(syntax, template) in templates(parser.format()) {
            if matches!(syntax, Syntax::Json) {
                let message = template.replace('@', &format!(r#""{ESCAPED}""#));
                check_call(parser.as_ref(), &matcher, &message, DECODED);
            }
        }
    }
}

#[test]
fn partial_and_damaged_calls_do_not_panic() {
    let matcher = ToolCallingMatcher::new(ToolChoice::Auto, None).unwrap();
    for parser in PARSERS.iter() {
        for &(syntax, template) in templates(parser.format()) {
            let message = render(syntax, template, MIXED);
            for (i, ch) in message.char_indices() {
                let prefix = &message[..i];
                let _ = parser.could_be_tool_call(prefix);
                let _ = matcher.prefix_could_be_tool(prefix);
                let damaged = format!("{prefix}\u{1f4bb}{}", &message[i + ch.len_utf8()..]);
                let _ = extract_model_specific_message(&damaged);
            }
        }
    }
}

#[test]
fn malformed_gemma_arguments_cross_diagnostic_limits() {
    for (prefix, limit) in [
        ("", KEY_LIMIT),
        ("v:[", BRACKET_LIMIT),
        ("v:{", BRACKET_LIMIT),
    ] {
        for ch in ['\u{e9}', '\u{4e2d}', '\u{1f4bb}'] {
            for offset in 1..ch.len_utf8() {
                let padding = "a".repeat(limit - offset - usize::from(!prefix.is_empty()));
                let raw = format!("{prefix}{padding}{ch}");
                assert!(super::gemma4::gemma4_args_to_json(&raw).is_err(), "{raw}");
            }
        }
    }
}

mod streaming;
