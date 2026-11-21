//! Inkling message parser.
//!
//! Format: `<|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>`,
//! next to `<|content_thinking|>` and `<|content_text|>` messages closed the same way.

use candle_core::Result;
use llguidance::api::{GrammarWithLexer, TopLevelGrammar};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::ToolFormatParser;
use crate::Tool;

pub(crate) const MESSAGE_START: &str = "<|message_model|>";
pub(crate) const MESSAGE_END: &str = "<|end_message|>";
pub(crate) const TURN_END: &str = "<|content_model_end_sampling|>";
pub(crate) const TOOL_CALL_START: &str = "<|content_invoke_tool_json|>";
pub(crate) const THINKING_START: &str = "<|content_thinking|>";
pub(crate) const TEXT_START: &str = "<|content_text|>";
const CONTENT_PREFIX: &str = "<|content_";
const CONTENT_SUFFIX: &str = "|>";
const THINKING_KIND: &str = "thinking";
const TOOL_CALL_KIND: &str = "invoke_tool_json";
const TEXT_KINDS: [&str; 3] = ["text", "tool_error", "invoke_tool_text"];
const ARGS_KEY: &str = "args";

#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct InklingToolCall {
    pub(crate) name: String,
    pub(crate) arguments: Value,
}

#[derive(Deserialize)]
struct RawToolCall {
    name: String,
    #[serde(default)]
    args: Value,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct InklingResponse {
    pub(crate) content: String,
    pub(crate) reasoning: String,
    pub(crate) tool_calls: Vec<InklingToolCall>,
    // Whether the text ends inside a message body.
    pub(crate) in_message: bool,
}

pub struct InklingParser;

impl ToolFormatParser for InklingParser {
    fn could_be_tool_call(&self, text: &str) -> bool {
        text.rfind(TOOL_CALL_START)
            .is_some_and(|start| !text[start..].contains(MESSAGE_END))
    }

    fn format(&self) -> super::ToolCallFormat {
        super::ToolCallFormat::Inkling
    }

    fn tool_call_grammar(&self, tools: &[Tool], text: &str) -> TopLevelGrammar {
        let named = message_name(text).and_then(|name| {
            tools
                .iter()
                .find(|tool| tool.function.name.as_str() == name)
        });
        let tools = named.map_or(tools, std::slice::from_ref);
        let (rules, schemas): (Vec<_>, Vec<_>) = tools
            .iter()
            .enumerate()
            .map(|(index, tool)| (format!("@call_{index}"), call_schema(tool, index)))
            .unzip();
        grammar(
            format!(
                "start: ({}) {}",
                rules.join(" | "),
                lark_literal(MESSAGE_END)
            ),
            schemas,
        )
    }

    fn required_tool_call_grammar(&self, tools: &[Tool]) -> TopLevelGrammar {
        required_tool_call_grammar(tools, &[MESSAGE_START])
    }

    fn parse(&self, message: &str) -> Result<Option<String>> {
        let calls = parse_inkling_response(message).tool_calls;
        if calls.is_empty() {
            return Ok(None);
        }
        serde_json::to_string(&calls)
            .map(Some)
            .map_err(candle_core::Error::msg)
    }
}

fn grammar(lark: String, schemas: Vec<GrammarWithLexer>) -> TopLevelGrammar {
    let mut grammars = vec![GrammarWithLexer::from_lark(lark)];
    grammars.extend(schemas);
    TopLevelGrammar {
        grammars,
        max_tokens: None,
    }
}

fn lark_literal(value: &str) -> String {
    serde_json::to_string(value).expect("string literals serialize")
}

fn call_schema(tool: &Tool, index: usize) -> GrammarWithLexer {
    let args = tool
        .function
        .strict_parameters_schema()
        .unwrap_or_else(|| json!({"type": "object"}));
    GrammarWithLexer {
        name: Some(format!("call_{index}")),
        json_schema: Some(json!({
            "type": "object",
            "properties": {
                "name": { "const": tool.function.name },
                ARGS_KEY: args,
            },
            "required": ["name", ARGS_KEY],
            "additionalProperties": false,
        })),
        ..Default::default()
    }
}

// `prefix` holds the control tokens still owed before the tool name of a fresh message.
pub(crate) fn required_tool_call_grammar(tools: &[Tool], prefix: &[&str]) -> TopLevelGrammar {
    let prefix = prefix
        .iter()
        .map(|token| lark_literal(token))
        .collect::<Vec<_>>()
        .join(" ");
    let mut branches = Vec::with_capacity(tools.len());
    let mut schemas = Vec::with_capacity(tools.len());
    for (index, tool) in tools.iter().enumerate() {
        branches.push(format!(
            "{prefix} {} {} @call_{index} {}",
            lark_literal(&tool.function.name),
            lark_literal(TOOL_CALL_START),
            lark_literal(MESSAGE_END),
        ));
        schemas.push(call_schema(tool, index));
    }
    grammar(
        format!(
            "start: ({}) {}",
            branches.join(" | "),
            lark_literal(TURN_END)
        ),
        schemas,
    )
}

// Name written between the last message header and its content marker.
fn message_name(text: &str) -> Option<&str> {
    let body = text.rfind(TOOL_CALL_START)?;
    let header = text[..body].rfind(MESSAGE_START)? + MESSAGE_START.len();
    let name = text[header..body].trim();
    (!name.is_empty() && !name.contains('<')).then_some(name)
}

fn trim_partial_control_token(text: &str) -> &str {
    let mut longest = 0;
    for token in [MESSAGE_END, TURN_END, MESSAGE_START] {
        for len in 1..token.len() {
            if text.ends_with(&token[..len]) {
                longest = longest.max(len);
            }
        }
    }
    &text[..text.len() - longest]
}

pub(crate) fn parse_inkling_response(message: &str) -> InklingResponse {
    let mut response = InklingResponse::default();
    let mut cursor = 0;
    while let Some(offset) = message[cursor..].find(CONTENT_PREFIX) {
        if message[cursor + offset..].starts_with(TURN_END) {
            break;
        }
        let kind_start = cursor + offset + CONTENT_PREFIX.len();
        let Some(kind_len) = message[kind_start..].find(CONTENT_SUFFIX) else {
            break;
        };
        let kind = &message[kind_start..kind_start + kind_len];
        let body_start = kind_start + kind_len + CONTENT_SUFFIX.len();
        let rest = &message[body_start..];
        let end = [MESSAGE_END, TURN_END]
            .into_iter()
            .filter_map(|delimiter| rest.find(delimiter).map(|at| (at, delimiter.len())))
            .min();
        let body = match end {
            Some((at, _)) => &rest[..at],
            None => trim_partial_control_token(rest),
        };
        if kind == THINKING_KIND {
            response.reasoning.push_str(body);
        } else if TEXT_KINDS.contains(&kind) {
            response.content.push_str(body);
        } else if kind == TOOL_CALL_KIND && end.is_some() {
            if let Ok(call) = serde_json::from_str::<RawToolCall>(body.trim()) {
                response.tool_calls.push(InklingToolCall {
                    name: call.name,
                    arguments: match call.args {
                        Value::Null => json!({}),
                        args => args,
                    },
                });
            }
        }
        let Some((at, len)) = end else {
            response.in_message = true;
            break;
        };
        cursor = body_start + at + len;
    }
    response
}

pub(crate) fn strip_tool_calls(message: &str) -> String {
    parse_inkling_response(message).content
}

#[cfg(test)]
mod tests {
    use super::*;

    struct GreedyTokenizerEnv(toktrie::TokTrie);

    impl toktrie::TokenizerEnv for GreedyTokenizerEnv {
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

    fn inkling_token_trie() -> toktrie::TokTrie {
        let mut tokens = (0_u8..=127).map(|byte| vec![byte]).collect::<Vec<_>>();
        let eos = u32::try_from(tokens.len()).unwrap();
        for token in [
            "<|endoftext|>",
            MESSAGE_START,
            MESSAGE_END,
            TURN_END,
            TOOL_CALL_START,
        ] {
            let mut bytes = vec![toktrie::TokTrie::SPECIAL_TOKEN_MARKER];
            bytes.extend_from_slice(token.as_bytes());
            tokens.push(bytes);
        }
        let vocab_size = u32::try_from(tokens.len()).unwrap();
        toktrie::TokTrie::from(&toktrie::TokRxInfo::new(vocab_size, eos), &tokens)
    }

    fn tool(name: &str) -> Tool {
        serde_json::from_value(json!({
            "type": "function",
            "function": { "name": name, "description": null, "parameters": null }
        }))
        .unwrap()
    }

    #[test]
    fn splits_reasoning_content_and_tool_calls() {
        let response = parse_inkling_response(concat!(
            "<|message_model|><|content_thinking|>Need weather.<|end_message|>",
            "<|message_model|><|content_text|>Checking.<|end_message|>",
            "<|message_model|>get_weather<|content_invoke_tool_json|>",
            r#"{"name":"get_weather","args":{"city":"Paris"}}<|end_message|>"#,
            "<|content_model_end_sampling|>",
        ));
        assert_eq!(response.reasoning, "Need weather.");
        assert_eq!(response.content, "Checking.");
        assert_eq!(
            response.tool_calls,
            vec![InklingToolCall {
                name: "get_weather".to_string(),
                arguments: json!({"city": "Paris"}),
            }]
        );
        assert!(!response.in_message);
    }

    #[test]
    fn streams_partial_messages_without_control_token_fragments() {
        let response = parse_inkling_response("<|message_model|><|content_text|>Hello<|end_mes");
        assert_eq!(response.content, "Hello");
        assert!(response.in_message);
        let response =
            parse_inkling_response("<|message_model|>f<|content_invoke_tool_json|>{\"name\":");
        assert!(response.tool_calls.is_empty());
        assert!(response.in_message);
    }

    #[test]
    fn open_tool_call_is_detected_until_it_closes() {
        let open = "<|message_model|>f<|content_invoke_tool_json|>{";
        assert!(InklingParser.could_be_tool_call(open));
        assert!(!InklingParser.could_be_tool_call(&format!("{open}}}<|end_message|>")));
        assert_eq!(message_name(open), Some("f"));
    }

    #[test]
    fn grammars_bind_the_header_name_to_the_call() {
        let tools = [tool("alpha"), tool("beta")];
        let required = InklingParser.required_tool_call_grammar(&tools);
        let lark = required.grammars[0].lark_grammar.as_ref().unwrap();
        assert!(
            lark.contains(r#""<|message_model|>" "beta" "<|content_invoke_tool_json|>" @call_1"#)
        );
        assert!(lark.ends_with(r#""<|end_message|>") "<|content_model_end_sampling|>""#));
        let continued = InklingParser
            .tool_call_grammar(&tools, "<|message_model|>beta<|content_invoke_tool_json|>");
        assert_eq!(continued.grammars.len(), 2);
        let schema = continued.grammars[1].json_schema.as_ref().unwrap();
        assert_eq!(schema["properties"]["name"]["const"], "beta");
    }

    #[test]
    fn required_grammar_stops_only_after_the_turn_end() {
        let trie = inkling_token_trie();
        let env: toktrie::TokEnv = std::sync::Arc::new(GreedyTokenizerEnv(trie.clone()));
        let factory = llguidance::ParserFactory::new_simple(&env).unwrap();
        let mut grammar = InklingParser.required_tool_call_grammar(&[tool("alpha")]);
        crate::tools::parsers::specialize_tool_call_grammar(&mut grammar, &trie);
        let lark = grammar.grammars[0].lark_grammar.as_ref().unwrap();
        assert!(lark.ends_with("<|end_message|>) <|content_model_end_sampling|>"));
        let mut matcher =
            crate::pipeline::llg::constraint_from_llg_grammar(&factory, grammar).unwrap();

        let special = |token: &str| trie.get_special_token(token).unwrap();
        let mut call = vec![special(MESSAGE_START)];
        call.extend(trie.greedy_tokenize(b"alpha"));
        call.push(special(TOOL_CALL_START));
        call.extend(trie.greedy_tokenize(br#"{"name":"alpha","args":{}}"#));
        call.push(special(MESSAGE_END));
        for token in call {
            matcher.consume_token(token).unwrap();
        }
        assert!(!matcher.is_stopped());
        assert!(!matcher.is_accepting().unwrap());
        let mask = matcher.compute_mask().unwrap();
        assert_eq!(mask.num_set(), 1);
        assert!(mask.is_allowed(special(TURN_END)));

        matcher.consume_token(special(TURN_END)).unwrap();
        assert!(matcher.is_stopped());
    }
}
