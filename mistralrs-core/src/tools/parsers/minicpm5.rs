//! `<function name="NAME"><param name="KEY">VALUE</param></function>` calls, with no wrapper around them.
use llguidance::api::{GrammarWithLexer, TopLevelGrammar};
use serde_json::{json, Map, Value};

use super::minicpm5_values::decode_entities;
use crate::Tool;

const FUNCTION_START: &str = "<function";
const FUNCTION_OPEN: &str = "<function name=\"";
const FUNCTION_CLOSE: &str = "</function>";
const PARAM_START: &str = "<param";
const PARAM_OPEN: &str = "<param name=\"";
const PARAM_CLOSE: &str = "</param>";
const CDATA_OPEN: &str = "<![CDATA[";
const CDATA_CLOSE: &str = "]]>";

/// The tokenizer has these unfinished tags as single special tokens.
pub(super) const PARTIAL_TAG_TOKENS: [&str; 2] = [FUNCTION_START, PARAM_START];

/// Width of the llguidance rule parameter that records which arguments were written.
const MAX_ANY_ORDER_ARGS: usize = 64;

fn split_name(text: &str) -> Option<(&str, &str)> {
    let (name, rest) = text.split_once("\">")?;
    (!name.is_empty() && !name.contains(['"', '<'])).then_some((name, rest))
}

fn split_value(text: &str) -> Option<(String, &str)> {
    if let Some(cdata) = text.strip_prefix(CDATA_OPEN) {
        let (value, rest) = cdata.split_once(CDATA_CLOSE)?;
        return Some((value.to_string(), rest.strip_prefix(PARAM_CLOSE)?));
    }
    let (value, rest) = text.split_once(PARAM_CLOSE)?;
    // Raw code may hold `<`, but one of our own tags means that a closing tag is missing
    let has_call_tag = [PARAM_OPEN, FUNCTION_OPEN, FUNCTION_CLOSE]
        .iter()
        .any(|tag| value.contains(tag));
    (!has_call_tag).then(|| (decode_entities(value), rest))
}

fn split_call(text: &str) -> Option<(Value, &str)> {
    let (name, mut rest) = split_name(text.strip_prefix(FUNCTION_OPEN)?)?;
    let mut arguments = Map::new();
    loop {
        rest = rest.trim_start();
        if let Some(rest) = rest.strip_prefix(FUNCTION_CLOSE) {
            return Some((json!({"name": name, "arguments": arguments}), rest));
        }
        let (key, value) = split_name(rest.strip_prefix(PARAM_OPEN)?)?;
        let (value, after) = split_value(value)?;
        if arguments.insert(key.into(), value.into()).is_some() {
            return None;
        }
        rest = after;
    }
}

fn ends_in_partial_opener(text: &str) -> bool {
    text.rfind(FUNCTION_START)
        .is_some_and(|start| FUNCTION_OPEN.starts_with(&text[start..]))
}

/// Returns `(calls_json, surrounding_text)`; one malformed call rejects the whole message.
pub(in crate::tools) fn extract(message: &str) -> Option<(String, String)> {
    let mut rest = message;
    let mut calls = Vec::new();
    let mut content = String::new();
    while let Some(start) = rest.find(FUNCTION_OPEN) {
        content.push_str(&rest[..start]);
        let (call, after) = split_call(&rest[start..])?;
        calls.push(call);
        rest = after;
    }
    if calls.is_empty() || ends_in_partial_opener(rest) {
        return None;
    }
    content.push_str(rest);
    Some((Value::Array(calls).to_string(), content))
}

/// Returns `(could_be_tool, is_complete_tool)`, like `ToolCallingMatcher::prefix_could_be_tool`.
pub(in crate::tools) fn prefix_status(text: &str) -> (bool, bool) {
    let could_be_tool = text.contains(FUNCTION_OPEN) || ends_in_partial_opener(text);
    // Parallel calls are consecutive, so more may follow until other text does
    let more_calls_possible = text.rfind(FUNCTION_CLOSE).is_some_and(|end| {
        let tail = text[end + FUNCTION_CLOSE.len()..].trim_start();
        FUNCTION_OPEN.starts_with(tail)
    });
    (
        could_be_tool,
        !more_calls_possible && extract(text).is_some(),
    )
}

pub(super) fn continuation_grammar(tools: &[Tool], text: &str) -> Option<TopLevelGrammar> {
    if text.ends_with(FUNCTION_OPEN) {
        Some(grammar(tools, ""))
    } else if text.ends_with(FUNCTION_START) {
        Some(grammar(tools, r#"" name=\"""#))
    } else {
        None
    }
}

pub(super) fn required_grammar(tools: &[Tool]) -> TopLevelGrammar {
    grammar(tools, r#""<function" " name=\"""#)
}

fn literal(value: &str) -> String {
    serde_json::to_string(value).expect("strings serialize to JSON")
}

/// Accepts each argument at most once in any order, and ends only when every required one is present.
fn any_order_rule(name: &str, required: &[String], optional: &[String]) -> String {
    let mut rule = format!("{name}::_: \"\"");
    if !required.is_empty() {
        rule.push_str(&format!(" %if is_ones([0:{}])", required.len()));
    }
    for (bit, param) in required.iter().chain(optional).enumerate() {
        rule.push_str(&format!(
            "\n  | {param} {name}::set_bit({bit}) %if bit_clear({bit})"
        ));
    }
    rule
}

fn arguments_rule(tool_idx: usize, tool: &Tool, rules: &mut Vec<String>) -> String {
    let parameters = tool.function.parameters.as_ref();
    let Some(properties) = parameters
        .and_then(|parameters| parameters.get("properties"))
        .and_then(Value::as_object)
    else {
        return "generic_param*".to_string();
    };
    let required_names = parameters
        .and_then(|parameters| parameters.get("required"))
        .and_then(Value::as_array);

    let mut required = Vec::new();
    let mut optional = Vec::new();
    for (param_idx, name) in properties.keys().enumerate() {
        let rule = format!("param_{tool_idx}_{param_idx}");
        let attribute = literal(&format!(" name=\"{name}\">"));
        rules.push(format!(
            r#"{rule}: WS? "<param" {attribute} value? "</param>""#
        ));
        if required_names.is_some_and(|names| names.iter().any(|required| required == name)) {
            required.push(rule);
        } else {
            optional.push(rule);
        }
    }

    match required.len() + optional.len() {
        0 => String::new(),
        1..=MAX_ANY_ORDER_ARGS => {
            let name = format!("args_{tool_idx}");
            rules.push(any_order_rule(&name, &required, &optional));
            format!("{name}::0x0")
        }
        _ => {
            required.extend(optional.iter().map(|rule| format!("{rule}?")));
            required.join(" ")
        }
    }
}

/// Any `<` that does not start one of `reserved`, spelled out because the lexer cannot backtrack.
fn raw_lt_rule(reserved: &[&str]) -> String {
    let escape = |ch: char| match ch {
        '/' | '[' => format!("\\{ch}"),
        _ => ch.to_string(),
    };
    let first = reserved
        .iter()
        .filter_map(|tag| tag.chars().nth(1))
        .map(escape)
        .collect::<String>();
    let mut alternatives = vec![format!(r#""<" /[^{first}]/"#)];
    for tag in reserved {
        for (idx, next) in tag.char_indices().skip(2) {
            alternatives.push(format!(r#""{}" /[^{}]/"#, &tag[..idx], escape(next)));
        }
    }
    alternatives.join(" | ")
}

fn grammar(tools: &[Tool], opener: &str) -> TopLevelGrammar {
    let mut rules = Vec::new();
    let mut calls = Vec::new();
    for (tool_idx, tool) in tools.iter().enumerate() {
        let name = literal(&format!("{}\">", tool.function.name));
        let arguments = arguments_rule(tool_idx, tool, &mut rules);
        rules.push(format!(
            r#"call_{tool_idx}: {name} {arguments} WS? "</function>""#
        ));
        calls.push(format!("call_{tool_idx}"));
    }
    if calls.is_empty() {
        calls.push("generic_call".to_string());
    }
    let lark = format!(
        r#"start: {opener} call (WS? "<function" " name=\"" call)*
call: {}
{}
generic_call: NAME "\">" generic_param* WS? "</function>"
generic_param: WS? "<param" " name=\"" NAME "\">" value? "</param>"
NAME: /[^"<]+/
value: CDATA | (TEXT | raw_lt_first) (TEXT | raw_lt)*
raw_lt_first: {}
raw_lt: {}
TEXT: /[^<]+/
CDATA: /<!\[CDATA\[(?:[^\]]|\]>|\]+[^\]>])*\]*\]\]>/
WS: /[ \t\r\n]+/
"#,
        calls.join(" | "),
        rules.join("\n"),
        raw_lt_rule(&[PARAM_CLOSE, CDATA_OPEN]),
        raw_lt_rule(&[PARAM_CLOSE]),
    );
    TopLevelGrammar {
        grammars: vec![GrammarWithLexer::from_lark(lark)],
        max_tokens: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::parsers::{
        build_required_tool_call_grammar, build_tool_call_grammar_with_format,
        specialize_tool_call_grammar,
    };
    use crate::tools::{ToolCallFormat, ToolCallingMatcher, ToolChoice};
    use std::sync::Arc;

    const FORMAT: Option<ToolCallFormat> = Some(ToolCallFormat::MiniCpm5);
    const CITY_CALL: &str =
        r#"<function name="weather"><param name="city">Paris</param></function>"#;

    struct TokenizerEnv(toktrie::TokTrie);

    impl toktrie::TokenizerEnv for TokenizerEnv {
        fn tok_trie(&self) -> &toktrie::TokTrie {
            &self.0
        }

        fn tokenize_bytes(&self, bytes: &[u8]) -> Vec<toktrie::TokenId> {
            self.0.greedy_tokenize(bytes)
        }

        fn tokenize_is_canonical(&self) -> bool {
            false
        }
    }

    fn tool(name: &str, properties: Value, required: Value) -> Tool {
        serde_json::from_value(json!({
            "type": "function",
            "function": {
                "name": name,
                "parameters": {"type": "object", "properties": properties, "required": required}
            }
        }))
        .unwrap()
    }

    fn tools() -> Vec<Tool> {
        vec![
            tool(
                "weather",
                json!({"city": {"type": "string"}, "days": {"type": "integer"}}),
                json!(["city"]),
            ),
            tool(
                "sum",
                json!({"nums": {"type": "array"}, "exact": {"type": "boolean"}}),
                json!(["nums"]),
            ),
            tool("stop", json!({}), json!([])),
        ]
    }

    fn matcher(tools: &[Tool], choice: ToolChoice) -> ToolCallingMatcher {
        ToolCallingMatcher::new_with_format(choice, Some(tools), FORMAT).unwrap()
    }

    fn calls(message: &str) -> (Option<String>, Vec<(String, Value)>) {
        let (content, calls) = matcher(&tools(), ToolChoice::Auto)
            .get_call_with_content(message)
            .unwrap();
        let calls = calls
            .into_iter()
            .map(|call| {
                let arguments = serde_json::from_str(&call.function.arguments).unwrap();
                (call.function.name, arguments)
            })
            .collect();
        (content, calls)
    }

    fn accepts(mut grammar: TopLevelGrammar, text: &str, special_tags: bool) -> bool {
        let tags: &[&str] = if special_tags {
            &[FUNCTION_START, FUNCTION_CLOSE, PARAM_START, PARAM_CLOSE]
        } else {
            &[]
        };
        let mut tokens = (0u8..=127).map(|byte| vec![byte]).collect::<Vec<_>>();
        let eos = u32::try_from(tokens.len()).unwrap();
        for tag in ["<eos>"].iter().chain(tags) {
            let mut token = vec![toktrie::TokTrie::SPECIAL_TOKEN_MARKER];
            token.extend_from_slice(tag.as_bytes());
            tokens.push(token);
        }
        let vocab_size = u32::try_from(tokens.len()).unwrap();
        let trie = toktrie::TokTrie::from(&toktrie::TokRxInfo::new(vocab_size, eos), &tokens);
        let env: toktrie::TokEnv = Arc::new(TokenizerEnv(trie.clone()));
        let factory = llguidance::ParserFactory::new_simple(&env).unwrap();
        specialize_tool_call_grammar(&mut grammar, &trie);
        let parser = factory.create_parser(grammar).unwrap();
        let mut matcher = llguidance::Matcher::new(Ok(parser));

        let mut rest = text;
        while !rest.is_empty() {
            let tag = tags.iter().find(|tag| rest.starts_with(**tag));
            let (token, len) = match tag {
                Some(tag) => (trie.get_special_token(tag).unwrap(), tag.len()),
                None => (u32::from(rest.as_bytes()[0]), 1),
            };
            if !matcher.compute_mask().unwrap().is_allowed(token) {
                return false;
            }
            matcher.consume_token(token).unwrap();
            rest = &rest[len..];
        }
        matcher.is_accepting().unwrap()
    }

    fn drive_call(names: &[&str]) -> String {
        let params = names
            .iter()
            .map(|name| format!(r#"<param name="{name}">1</param>"#))
            .collect::<String>();
        format!(r#"<function name="drive">{params}</function>"#)
    }

    fn accepts_drive(tool: &Tool, names: &[&str]) -> bool {
        let grammar = build_required_tool_call_grammar(FORMAT, std::slice::from_ref(tool));
        accepts(grammar, &drive_call(names), true)
    }

    #[test]
    fn extracts_typed_calls_and_keeps_surrounding_text() {
        let city = "\u{5317}\u{4eac}";
        let message = format!(
            r#"Head <function name="weather">
  <param name="city">{city}</param>
  <param name="days">3</param>
</function> between <function name="sum"><param name="nums">[7, 8]</param><param name="exact">false</param></function><function name="stop"></function> tail"#
        );
        let (content, calls) = calls(&message);
        assert_eq!(content.as_deref(), Some("Head  between  tail"));
        assert_eq!(
            calls,
            [
                ("weather".into(), json!({"city": city, "days": 3})),
                ("sum".into(), json!({"nums": [7, 8], "exact": false})),
                ("stop".into(), json!({})),
            ]
        );
    }

    #[test]
    fn parallel_unicode_calls_require_minicpm5() {
        let text = "e\u{301}\u{1f469}\u{200d}\u{1f4bb}";
        let city = "\u{5317}\u{4eac} &amp; \u{1f680}";
        let message = format!(
            r#"{text}<function name="weather"><param name="city">{city}</param></function><function name="weather"><param name="city"><![CDATA[{city}]]></param></function>"#
        );
        let automatic = ToolCallingMatcher::new(ToolChoice::Auto, Some(&tools())).unwrap();
        let (content, calls) = automatic.get_call_with_content(&message).unwrap();
        assert_eq!(content.as_deref(), Some(message.as_str()));
        assert!(calls.is_empty());

        let (content, calls) = matcher(&tools(), ToolChoice::Auto)
            .get_call_with_content(&message)
            .unwrap();
        assert_eq!(content.as_deref(), Some(text));
        assert_eq!(calls.len(), 2);
        for (index, expected) in ["\u{5317}\u{4eac} & \u{1f680}", city].iter().enumerate() {
            let call = &calls[index];
            assert_eq!(call.index, index);
            assert_eq!(call.function.name, "weather");
            let args: Value = serde_json::from_str(&call.function.arguments).unwrap();
            assert_eq!(args, json!({"city": expected}));
        }
    }

    #[test]
    fn cdata_keeps_whitespace_and_call_markup() {
        let nested = format!("Beijing</param></function>{CITY_CALL}<![CDATA[ x");
        for city in ["  a\n\tb  ", "R&D <x>", "&lt;", nested.as_str()] {
            let message = format!(
                r#"<function name="weather"><param name="city"><![CDATA[{city}]]></param></function>"#
            );
            let expected = (None, vec![("weather".into(), json!({"city": city}))]);
            assert_eq!(calls(&message), expected);
        }
    }

    #[test]
    fn json_text_argument_named_arguments_is_untouched() {
        let tools = [tool(
            "run",
            json!({"arguments": {"type": "string"}}),
            json!([]),
        )];
        let calls = matcher(&tools, ToolChoice::Auto)
            .get_call(r#"<function name="run"><param name="arguments">{"a": 1}</param></function>"#)
            .unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].function.arguments).unwrap(),
            json!({"arguments": r#"{"a": 1}"#})
        );
    }

    #[test]
    fn malformed_calls_stay_text_and_block_valid_ones() {
        for call in [
            r#"<function name="weather"><param name="city">Paris</function>"#,
            r#"<function name="weather"><param name="city">Paris<param name="days">3</param></function>"#,
            r#"<function name="weather"><param name="city">Paris</param>"#,
            r#"<function name="weather"><param name="city">Paris</param><param name="city">Rome</param></function>"#,
            r#"<function name="weather"><param name="city"><![CDATA[Paris</param></function>"#,
            r#"<function name="weather"><param>Paris</param></function>"#,
            r#"<function name="weather" id="1"><param name="city">Paris</param></function>"#,
            r#"<function name=""></function>"#,
            "<function",
        ] {
            assert_eq!(calls(call), (Some(call.to_string()), vec![]));
            assert_eq!(calls(&format!("{CITY_CALL}{call}")).1, [], "{call}");
        }
    }

    #[test]
    fn required_choice_fails_without_a_valid_call() {
        let matcher = matcher(&tools(), ToolChoice::Required);
        assert_eq!(matcher.get_call(CITY_CALL).unwrap().len(), 1);
        assert!(matcher.get_call("Sunny.").is_err());
        assert!(matcher.get_call(r#"<function name="weather">"#).is_err());
    }

    #[test]
    fn streamed_prefixes_stay_buffered_until_other_text_follows() {
        let tools = tools();
        let matcher = matcher(&tools, ToolChoice::Auto);
        let message = format!("Sure. {CITY_CALL}{CITY_CALL}");
        let start = message.find(FUNCTION_START).unwrap() + FUNCTION_START.len();
        for end in 0..=message.len() {
            let prefix = &message[..end];
            let status = matcher.prefix_could_be_tool(prefix).unwrap();
            assert_eq!(status, (end >= start, false), "{prefix}");
        }
        let status = matcher.prefix_could_be_tool(&format!("{message} Done."));
        assert_eq!(status.unwrap(), (true, true));
        for text in ["<functionality", "a < b"] {
            let status = matcher.prefix_could_be_tool(text).unwrap();
            assert_eq!(status, (false, false), "{text}");
        }
    }

    #[test]
    fn grammar_accepts_parallel_calls_with_and_without_special_tags() {
        let text = format!(
            r#"{CITY_CALL}
<function name="weather"><param name="days">2</param><param name="city"><![CDATA[a]] <b> & ]]></param></function>"#
        );
        for special_tags in [false, true] {
            let required = build_required_tool_call_grammar(FORMAT, &tools());
            assert!(accepts(required.clone(), &text, special_tags));
            assert!(!accepts(required, "Sunny.", special_tags));
            for prefix in [FUNCTION_START, FUNCTION_OPEN] {
                let grammar = build_tool_call_grammar_with_format(prefix, &tools(), FORMAT);
                let rest = &text[prefix.len()..];
                assert!(accepts(grammar.unwrap(), rest, special_tags), "{prefix}");
            }
        }
    }

    #[test]
    fn raw_code_values_are_allowed_and_kept() {
        for code in [
            "if 1 < 2 and True:\n    print('a & b')",
            "x << 2",
            "a<b></b></p></pre> &amp;",
            "<!DOCTYPE html><!-- c -->",
            "<![if x]> <![CDATA[ y ]]>",
            "<div class=\"x\"></div>",
        ] {
            let call =
                format!(r#"<function name="weather"><param name="city">{code}</param></function>"#);
            for special_tags in [false, true] {
                let grammar = build_required_tool_call_grammar(FORMAT, &tools());
                assert!(accepts(grammar, &call, special_tags), "{code}");
            }
            let expected = (None, vec![("weather".into(), json!({"city": code}))]);
            assert_eq!(calls(&call), expected);
        }
    }

    #[test]
    fn grammar_allows_any_names_when_tools_have_no_schema() {
        let mut tool = tool("drive", json!({}), json!([]));
        tool.function.parameters = None;
        assert!(accepts_drive(&tool, &["x", "max speed"]));
        let grammar = build_required_tool_call_grammar(FORMAT, &[]);
        assert!(accepts(grammar, &drive_call(&["x"]), true));
    }

    #[test]
    fn grammar_accepts_arguments_in_any_order_once() {
        let any = json!({});
        let tool = tool(
            "drive",
            json!({"speed": any, "a": any, "b": any, "mode": any}),
            json!(["a", "b"]),
        );
        for names in [
            &["a", "b"][..],
            &["b", "a"],
            &["mode", "b", "speed", "a"],
            &["a", "b", "mode", "speed"],
        ] {
            assert!(accepts_drive(&tool, names), "{names:?}");
        }
        for names in [
            &[][..],
            &["a"],
            &["mode", "speed", "b"],
            &["a", "b", "a"],
            &["a", "b", "mode", "mode"],
            &["a", "b", "other"],
        ] {
            assert!(!accepts_drive(&tool, names), "{names:?}");
        }
    }

    #[test]
    fn grammar_handles_empty_and_very_wide_tools() {
        let empty = tool("drive", json!({}), json!([]));
        assert!(accepts_drive(&empty, &[]));
        assert!(!accepts_drive(&empty, &["x"]));

        for count in [MAX_ANY_ORDER_ARGS, MAX_ANY_ORDER_ARGS + 1] {
            let names = (0..count).map(|i| format!("p{i}")).collect::<Vec<_>>();
            let properties = names
                .iter()
                .map(|name| (name.clone(), json!({})))
                .collect::<Map<_, _>>();
            let wide = tool("drive", properties.into(), json!(names));
            let mut order = wide.function.parameters.as_ref().unwrap()["properties"]
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>();
            assert!(accepts_drive(&wide, &order), "{count}");
            order.reverse();
            assert_eq!(accepts_drive(&wide, &order), count <= MAX_ANY_ORDER_ARGS);
        }
    }

    #[test]
    fn other_formats_ignore_the_opening_tag() {
        let llama_call = r#"<function=weather>{"city": "Paris"}</function>"#;
        for format in [
            None,
            Some(ToolCallFormat::Llama),
            Some(ToolCallFormat::Qwen),
        ] {
            assert!(
                build_tool_call_grammar_with_format(FUNCTION_START, &tools(), format).is_none()
            );
            let matcher =
                ToolCallingMatcher::new_with_format(ToolChoice::Auto, Some(&tools()), format)
                    .unwrap();
            for text in [FUNCTION_START, CITY_CALL, llama_call] {
                assert!(matcher.get_call(text).unwrap().is_empty());
                let status = matcher.prefix_could_be_tool(text).unwrap();
                assert_eq!(status, (false, false), "{text}");
            }
        }
    }
}
