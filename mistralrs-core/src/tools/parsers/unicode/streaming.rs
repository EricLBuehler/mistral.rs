use super::super::{atem, inkling, ToolCallFormat, ToolFormatParser, PARSERS};
use super::{render, templates, Syntax, MIXED};
use crate::reasoning_parsers::TagReasoningContext;
use crate::tools::{
    state::ToolCallParse, CalledFunctionParameters, ToolCallResponse, ToolCallState,
    ToolCallingMatcher, ToolChoice,
};
use serde_json::{json, Value};

const CONTENT: &str = "caf\u{e9}\u{1f4bb}\u{4e2d}";
const REASONING: &str = "e\u{301}\u{200d}\u{1f469}\u{639}";
const SECOND: &str = "\u{429}\u{4e2d}\u{1f680}";

#[derive(Debug, PartialEq)]
struct Call {
    name: String,
    arguments: Value,
}

#[derive(Debug, Default, PartialEq)]
struct Response {
    content: String,
    reasoning: String,
    calls: Vec<Call>,
}

impl Response {
    fn append_calls(&mut self, calls: Vec<ToolCallResponse>, context: &str) {
        for call in calls {
            // The core emits whole calls, so each index must appear exactly once in order.
            assert_eq!(
                call.index,
                self.calls.len(),
                "{context}: unexpected call index"
            );
            self.calls.push(Call {
                name: call.function.name,
                arguments: serde_json::from_str(&call.function.arguments)
                    .unwrap_or_else(|err| panic!("{context}: {err}")),
            });
        }
    }

    fn append(&mut self, delta: ToolCallParse, context: &str) {
        self.content
            .push_str(delta.content.as_deref().unwrap_or_default());
        self.reasoning
            .push_str(delta.reasoning_content.as_deref().unwrap_or_default());
        self.append_calls(delta.tool_calls, context);
    }
}

struct Case {
    format: ToolCallFormat,
    input: String,
    visible: String,
    expected: Response,
    tools: Vec<crate::Tool>,
}

impl Case {
    fn new(format: ToolCallFormat, syntax: Syntax, template: &str) -> Self {
        let mut calls = vec![Call {
            name: "echo".into(),
            arguments: json!({"v": MIXED}),
        }];
        let mut body = render(syntax, template, MIXED);
        if matches!(
            format,
            ToolCallFormat::Atem
                | ToolCallFormat::Inkling
                | ToolCallFormat::Flint
                | ToolCallFormat::Qwen
                | ToolCallFormat::DeepSeek
                | ToolCallFormat::Gemma4
        ) {
            let second = render(syntax, template, SECOND).replace("echo", "repeat");
            if format == ToolCallFormat::Atem {
                body = format!(
                    "{}<|eom|><|start|>assistant",
                    body.strip_suffix("<|eot|>").unwrap()
                );
            }
            body.push_str(&second);
            calls.push(Call {
                name: "repeat".into(),
                arguments: json!({"v": SECOND}),
            });
        }
        let visible = format!("{CONTENT}{body}");
        let input = match format {
            ToolCallFormat::Atem => format!(" to=self<|message|>{REASONING}<|eom|><|start|>assistant to=user<|message|>{CONTENT}<|eom|><|start|>assistant{body}"),
            ToolCallFormat::Inkling => format!("<|message_model|><|content_thinking|>{REASONING}<|end_message|><|message_model|><|content_text|>{CONTENT}<|end_message|>{body}"),
            _ => format!("<think>{REASONING}</think>{visible}"),
        };
        let tools = serde_json::from_value(json!([
            {"type":"function","function":{"name":"echo"}},
            {"type":"function","function":{"name":"repeat"}}
        ]))
        .unwrap();
        Self {
            format,
            input,
            visible,
            tools,
            expected: Response {
                content: CONTENT.into(),
                reasoning: REASONING.into(),
                calls,
            },
        }
    }

    fn state(&self) -> ToolCallState {
        ToolCallState::new(ToolChoice::Auto, Some(&self.tools), Some(self.format)).unwrap()
    }

    fn complete(&self, parser: &dyn ToolFormatParser, context: &str) -> Response {
        let mut state = self.state();
        let mut tags = TagReasoningContext::new_think_tags();
        let text = if state.has_reasoning() {
            state.observe_token(0, self.input.as_bytes());
            &self.input
        } else {
            tags.process_text(&self.input);
            tags.finalize();
            assert_eq!(tags.content().as_ref(), Some(&self.visible), "{context}");
            &self.visible
        };
        let direct = parser
            .parse(text)
            .unwrap_or_else(|err| panic!("{context}: {err}"))
            .unwrap_or_else(|| panic!("{context}: missing direct call"));
        let direct: Vec<CalledFunctionParameters> = if direct.starts_with('[') {
            serde_json::from_str(&direct)
        } else {
            serde_json::from_str(&direct).map(|call| vec![call])
        }
        .unwrap_or_else(|err| panic!("{context}: {err}"));
        let direct_calls: Vec<_> = direct
            .into_iter()
            .map(|call| Call {
                name: call.name,
                arguments: call.parameters,
            })
            .collect();
        assert_eq!(direct_calls, self.expected.calls, "{context}: direct");
        let matcher = ToolCallingMatcher::new(ToolChoice::Auto, None).unwrap();
        let (content, calls) = matcher
            .get_call_with_content(text)
            .unwrap_or_else(|err| panic!("{context}: {err}"));
        let mut dispatched = Response::default();
        dispatched.append_calls(calls, context);
        assert_eq!(dispatched.calls, self.expected.calls, "{context}: dispatch");
        assert_eq!(
            dispatched.calls, direct_calls,
            "{context}: dispatch vs direct"
        );
        // Only native strategies interpret channel headers and separate reasoning.
        let (content, reasoning) = match self.format {
            ToolCallFormat::Atem => {
                let response = atem::parse_atem_response(text).unwrap();
                (response.content, response.reasoning)
            }
            ToolCallFormat::Inkling => {
                let response = inkling::parse_inkling_response(text);
                (response.content, response.reasoning)
            }
            _ => (
                content.unwrap_or_default(),
                tags.reasoning_content().unwrap_or_default(),
            ),
        };
        dispatched.content = content;
        dispatched.reasoning = reasoning;
        assert_eq!(dispatched, self.expected, "{context}: channels");
        state.finalize();
        let parsed = state
            .finalize_for_response(&self.input, tags.content(), tags.reasoning_content(), None)
            .unwrap_or_else(|err| panic!("{context}: {err}"));
        let mut response = Response::default();
        response.append(parsed, context);
        assert_eq!(response, self.expected, "{context}: complete");
        assert_eq!(response, dispatched, "{context}: complete vs dispatch");
        response
    }

    fn stream(&self, chunks: &[&[u8]], as_text: bool, context: &str) -> Response {
        let mut state = self.state();
        let mut tags = TagReasoningContext::new_think_tags();
        let native = state.has_reasoning();
        let mut pending = String::new();
        let mut output = Response::default();
        for chunk in chunks.iter().copied().map(Some).chain([None]) {
            let done = chunk.is_none();
            if let Some(bytes) = chunk {
                if native {
                    state.observe_token(0, bytes);
                } else if as_text {
                    tags.process_text(std::str::from_utf8(bytes).unwrap());
                } else {
                    tags.process_bytes(bytes);
                }
            } else {
                tags.finalize();
                state.finalize();
            }
            let content = if native {
                output
                    .reasoning
                    .push_str(&state.reasoning_delta().unwrap_or_default());
                state.content_delta()
            } else {
                output
                    .reasoning
                    .push_str(&tags.get_reasoning_delta().unwrap_or_default());
                pending.push_str(&tags.get_content_delta().unwrap_or_default());
                // The text strategy is stateless. Hold potential markup through the last parallel call.
                if !done && pending.contains(['<', '[']) {
                    state
                        .prefix_status(&pending)
                        .unwrap_or_else(|err| panic!("{context}: {err}"));
                    None
                } else {
                    Some(std::mem::take(&mut pending))
                }
            };
            let delta = state
                .parse_streaming(content, "", None, !native, done)
                .unwrap_or_else(|err| panic!("{context}: {err}"));
            output.append(delta, context);
            assert!(
                self.expected.content.starts_with(&output.content),
                "{context}: {output:?}"
            );
            assert!(
                self.expected.reasoning.starts_with(&output.reasoning),
                "{context}: {output:?}"
            );
        }
        output
    }
}

#[test]
fn streaming_chunk_invariance() {
    for parser in PARSERS.iter() {
        for &(syntax, template) in templates(parser.format()) {
            let case = Case::new(parser.format(), syntax, template);
            let label = format!("{:?} {syntax:?}", case.format);
            let complete = case.complete(parser.as_ref(), &label);
            let bytes = case.input.as_bytes();
            for as_text in [false, true] {
                if as_text && case.state().has_reasoning() {
                    continue;
                }
                let unit = if as_text { "chars" } else { "bytes" };
                let check = |chunks: &[&[u8]], schedule: &str| {
                    let context = format!("{label} {unit} {schedule}");
                    let streamed = case.stream(chunks, as_text, &context);
                    assert_eq!(streamed, case.expected, "{context}: fixture");
                    assert_eq!(streamed, complete, "{context}: complete");
                };
                crate::test_chunks::for_each_chunking(
                    bytes,
                    |i| !as_text || case.input.is_char_boundary(i),
                    check,
                );
            }
        }
    }
}
