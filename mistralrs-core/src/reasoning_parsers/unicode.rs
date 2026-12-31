use super::{format::ReasoningFormat, TagReasoningContext};
use crate::test_chunks::for_each_chunking;
use crate::tools::{parsers::inkling, ToolCallFormat, ToolCallState, ToolChoice};

const VISIBLE: &str = "caf\u{e9}\u{4e2d}\u{1f469}\u{200d}\u{1f4bb}";
const HIDDEN: &str = "e\u{301}\u{639}\u{1f680}\u{fffd}";
const TAGS: &[(ReasoningFormat, &str, &str, &str)] = &[
    (ReasoningFormat::ThinkTags, "<think>", "</think>", ""),
    (
        ReasoningFormat::GemmaChannel,
        "<|channel>",
        "<channel|>",
        "thought\n",
    ),
    (
        ReasoningFormat::GemmaThought,
        "<unused94>",
        "<unused95>",
        "thought\n",
    ),
];

#[derive(Default, Debug)]
struct Output {
    content: String,
    reasoning: String,
}

impl Output {
    fn append(&mut self, content: Option<String>, reasoning: Option<String>) {
        self.content.push_str(&content.unwrap_or_default());
        self.reasoning.push_str(&reasoning.unwrap_or_default());
    }

    fn check(&self, content: &str, reasoning: &str, context: &str) {
        assert_eq!(self.content, content, "{context}: visible");
        assert_eq!(self.reasoning, reasoning, "{context}: reasoning");
    }

    fn drain(&mut self, parser: &mut TagReasoningContext, context: &str) {
        self.append(parser.get_content_delta(), parser.get_reasoning_delta());
        assert_eq!(parser.get_content_delta(), None, "{context}");
        assert_eq!(parser.get_reasoning_delta(), None, "{context}");
        self.check(
            &parser.content().unwrap_or_default(),
            &parser.reasoning_content().unwrap_or_default(),
            context,
        );
    }
}

fn check_tags(format: ReasoningFormat, prompt: &str, input: &[u8], content: &str, reasoning: &str) {
    let valid = std::str::from_utf8(input).ok();
    for text in [false, true] {
        if text && valid.is_none() {
            continue;
        }
        let unit = if text { "chars" } else { "bytes" };
        let label = format!(
            "{} {prompt:?} {:?} {unit}",
            format.tag_parser(prompt).unwrap().closing_text(),
            String::from_utf8_lossy(input)
        );
        for_each_chunking(
            input,
            |i| !text || valid.unwrap().is_char_boundary(i),
            |chunks, schedule| {
                let mut parser = format.tag_parser(prompt).unwrap();
                let context = format!("{label} {schedule}");
                let mut output = Output::default();
                for chunk in chunks {
                    if text {
                        parser.process_text(std::str::from_utf8(chunk).unwrap());
                    } else {
                        parser.process_bytes(chunk);
                    }
                    output.drain(&mut parser, &context);
                    assert!(
                        content.starts_with(&output.content)
                            && reasoning.starts_with(&output.reasoning),
                        "{context}: {output:?}"
                    );
                }
                parser.finalize();
                output.drain(&mut parser, &context);
                output.check(content, reasoning, &context);
            },
        );
    }
}

#[test]
fn tagged_messages() {
    for &(format, open, close, header) in TAGS {
        let check = |input: &str, content: &str, reasoning: &str| {
            check_tags(format, "", input.as_bytes(), content, reasoning)
        };
        check("", "", "");
        check(
            &format!("{VISIBLE}{close}{open}{header}{HIDDEN}{close}{open}{VISIBLE}{close}{HIDDEN}"),
            &format!("{VISIBLE}{HIDDEN}"),
            &format!("{HIDDEN}{VISIBLE}"),
        );
        let partial_open = &open[..open.len() - 1];
        let partial_close = &close[..close.len() - 1];
        let literal = format!("{VISIBLE}{partial_open}{HIDDEN}{partial_close}");
        check(&literal, &literal, "");
        check(&format!("{open}{literal}"), "", &literal);
        if !header.is_empty() {
            check(&format!("{open}thou"), "", "thou");
            check(
                &format!("{open}thou{HIDDEN}{close}"),
                "",
                &format!("thou{HIDDEN}"),
            );
        }
    }
}

#[test]
fn prompt_started_reasoning() {
    let input = format!("{HIDDEN}</think>{VISIBLE}");
    check_tags(
        ReasoningFormat::ThinkTags,
        "<think>\n",
        input.as_bytes(),
        VISIBLE,
        HIDDEN,
    );
    let input = format!("thought\n{HIDDEN}<channel|>{VISIBLE}");
    check_tags(
        ReasoningFormat::GemmaChannel,
        "<|think|>",
        input.as_bytes(),
        VISIBLE,
        HIDDEN,
    );
    let fallback = format!("thou{VISIBLE}");
    check_tags(
        ReasoningFormat::GemmaChannel,
        "<|think|>",
        fallback.as_bytes(),
        &fallback,
        "",
    );
}

#[test]
fn incomplete_and_invalid_utf8() {
    check_tags(
        ReasoningFormat::ThinkTags,
        "",
        b"a\xff<think>b\xc3</think><thi\xf0\x9f",
        "a\u{fffd}<thi\u{fffd}",
        "b\u{fffd}",
    );
    check_tags(
        ReasoningFormat::ThinkTags,
        "",
        b"<think>x</th\xc3",
        "",
        "x</th\u{fffd}",
    );
}

#[test]
fn inkling_messages() {
    let input = format!("<|message_model|><|content_thinking|>{HIDDEN}<|end_message|><|message_model|><|content_text|>{VISIBLE}<|end_message|>");
    let complete = inkling::parse_inkling_response(&input);
    assert_eq!(complete.content, VISIBLE);
    assert_eq!(complete.reasoning, HIDDEN);
    for_each_chunking(
        input.as_bytes(),
        |_| true,
        |chunks, schedule| {
            let context = format!("Inkling bytes {schedule}");
            let mut state =
                ToolCallState::new(ToolChoice::Auto, None, Some(ToolCallFormat::Inkling)).unwrap();
            let mut output = Output::default();
            for chunk in chunks {
                state.observe_token(0, chunk);
                output.append(state.content_delta(), state.reasoning_delta());
            }
            state.finalize();
            output.append(state.content_delta(), state.reasoning_delta());
            output.check(&complete.content, &complete.reasoning, &context);
            output.check(
                &state.content().unwrap_or_default(),
                &state.reasoning_content().unwrap_or_default(),
                &context,
            );
        },
    );
}

#[test]
fn native_tags_and_literal_text() {
    for &(format, open, close, header) in TAGS {
        let mut tokenizer =
            tokenizers::Tokenizer::new(tokenizers::models::wordlevel::WordLevel::default());
        tokenizer
            .add_special_tokens(&[open, close].map(|tag| tokenizers::AddedToken::from(tag, true)));
        let visible = format!("{VISIBLE}{open}");
        let hidden = format!("{HIDDEN}{close}");
        let body = format!("{header}{hidden}");
        for_each_chunking(
            body.as_bytes(),
            |_| true,
            |chunks, schedule| {
                let context = format!("{open} native bytes {schedule}");
                let mut parser = format.tag_parser("").unwrap();
                parser.configure_special_tokens(&tokenizer);
                let mut output = Output::default();
                parser.process_token_bytes(visible.as_bytes(), false);
                parser.process_token_bytes(open.as_bytes(), true);
                output.drain(&mut parser, &context);
                for chunk in chunks {
                    parser.process_token_bytes(chunk, false);
                    output.drain(&mut parser, &context);
                }
                parser.process_token_bytes(close.as_bytes(), true);
                parser.finalize();
                output.drain(&mut parser, &context);
                output.check(&visible, &hidden, &context);
                assert!(!parser.is_in_think_block(), "{context}");
            },
        );
    }
}
