//! Llama tool call parser.
//!
//! Format: `<|python_tag|>{"name":"...", "parameters":{...}}`

use llguidance::api::TopLevelGrammar;

use super::{ToolFormatParser, LLAMA_TOOL_TAG};
use crate::Tool;

pub struct LlamaParser;

impl ToolFormatParser for LlamaParser {
    fn could_be_tool_call(&self, text: &str) -> bool {
        text.contains(LLAMA_TOOL_TAG)
    }

    fn format(&self) -> super::ToolCallFormat {
        super::ToolCallFormat::Llama
    }

    fn tool_call_grammar(&self, tools: &[Tool], _text: &str) -> TopLevelGrammar {
        crate::tools::grammar::build_json_format_grammar(
            r#"start: @json_body"#.to_string(),
            tools,
            "parameters",
            false,
        )
    }

    fn required_tool_call_grammar(&self, tools: &[Tool]) -> TopLevelGrammar {
        crate::tools::grammar::build_json_format_grammar(
            r#"start: "<|python_tag|>" @json_body"#.to_string(),
            tools,
            "parameters",
            false,
        )
    }

    fn parse(&self, message: &str) -> candle_core::Result<Option<String>> {
        Ok(message
            .split_once(LLAMA_TOOL_TAG)
            .map(|(_, payload)| payload.to_owned()))
    }
}

#[cfg(test)]
mod tests {
    use super::LlamaParser;
    use crate::tools::{parsers::ToolFormatParser, ToolCallingMatcher, ToolChoice};

    #[test]
    fn parses_tool_call_after_text() {
        let parsed = LlamaParser
            .parse(r#"I'll check.<|python_tag|>{"name":"search","parameters":{"query":"rust"}}"#)
            .unwrap()
            .unwrap();
        assert_eq!(parsed, r#"{"name":"search","parameters":{"query":"rust"}}"#);
    }

    #[test]
    fn truncated_llama_call_preserves_visible_text() {
        let matcher = ToolCallingMatcher::new(ToolChoice::Auto, None).unwrap();
        let prefix = "  caf\u{e9}\u{1f4bb}\u{4e2d}\n";
        let payload = r#"{"name":"echo","parameters":{"v":"\u4e2d"}}"#;
        for (end, _) in payload.char_indices() {
            let tail = &payload[..end];
            let tagged = format!("<|python_tag|>{tail}");
            let (combined, calls) = matcher
                .get_call_with_content(&format!("{prefix}{tagged}"))
                .unwrap();
            let (separate, other_calls) = matcher.get_call_with_content(&tagged).unwrap();
            assert!(calls.is_empty() && other_calls.is_empty(), "cut at {end}");
            assert_eq!(separate.as_deref(), Some(tail), "cut at {end}");
            assert_eq!(combined.unwrap(), format!("{prefix}{tail}"), "cut at {end}");
        }
    }

    #[test]
    fn llama_fallback_only_applies_to_optional_unparsed_calls() {
        let matcher = ToolCallingMatcher::new(ToolChoice::Auto, None).unwrap();
        let message = r#"hello<|python_tag|>{"name":"echo","parameters":{"v":1}}"#;
        let (text, calls) = matcher.get_call_with_content(message).unwrap();
        assert_eq!(text.as_deref(), Some("hello"));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "echo");
        let required = ToolCallingMatcher::new(ToolChoice::Required, None).unwrap();
        assert!(required
            .get_call_with_content("hello<|python_tag|>{")
            .is_err());
    }
}
