//! Turns the text of MiniCPM5 arguments into JSON values, reading them as vLLM and SGLang do.
use std::collections::{BTreeSet, HashMap};

use serde_json::{Map, Number, Value};

use crate::{tools::ToolCallResponse, Tool};

const SHORT_UNICODE_DIGITS: usize = 4;
const LONG_UNICODE_DIGITS: usize = 8;
const XML_ENTITIES: [(&str, char); 5] = [
    ("amp", '&'),
    ("lt", '<'),
    ("gt", '>'),
    ("quot", '"'),
    ("apos", '\''),
];

/// `None` means that any type is allowed.
type Types = Option<BTreeSet<&'static str>>;

/// Text that is not valid XML, such as raw code, is returned as written.
pub(super) fn decode_entities(raw: &str) -> String {
    try_decode_entities(raw).unwrap_or_else(|| raw.to_string())
}

fn try_decode_entities(raw: &str) -> Option<String> {
    if raw.contains('<') {
        return None;
    }
    let mut parts = raw.split('&');
    let mut decoded = parts.next()?.to_string();
    for part in parts {
        let (entity, text) = part.split_once(';')?;
        decoded.push(decode_entity(entity)?);
        decoded.push_str(text);
    }
    Some(decoded)
}

fn decode_entity(entity: &str) -> Option<char> {
    let Some(code) = entity.strip_prefix('#') else {
        let known = XML_ENTITIES.iter().find(|(name, _)| *name == entity);
        return known.map(|(_, ch)| *ch);
    };
    let (digits, radix) = match code.strip_prefix('x') {
        Some(hex) => (hex, 16),
        None => (code, 10),
    };
    if !digits.chars().all(|ch| ch.is_digit(radix)) {
        return None;
    }
    char::from_u32(u32::from_str_radix(digits, radix).ok()?).filter(|ch| *ch != '\0')
}

pub(in crate::tools) fn coerce_arguments(
    tools: &[Tool],
    calls: &mut [ToolCallResponse],
) -> anyhow::Result<()> {
    for call in calls {
        let Some(tool) = tools
            .iter()
            .find(|tool| tool.function.name == call.function.name)
        else {
            continue;
        };
        let root = serde_json::to_value(&tool.function.parameters)?;
        let mut refs = HashMap::new();
        let mut arguments: Map<String, Value> = serde_json::from_str(&call.function.arguments)?;
        for (name, value) in &mut arguments {
            let Value::String(raw) = value else {
                continue;
            };
            let schema = root
                .get("properties")
                .and_then(|properties| properties.get(name))
                .or_else(|| root.get("additionalProperties"));
            let types = schema.and_then(|schema| allowed_types(schema, &root, &mut refs));
            if let Some(decoded) = decode_value(raw, &types) {
                *value = decoded;
            }
        }
        call.function.arguments = serde_json::to_string(&arguments)?;
    }
    Ok(())
}

/// Returns `None` when the text itself is the value.
fn decode_value(raw: &str, types: &Types) -> Option<Value> {
    let string_allowed = types.as_ref().is_some_and(|types| types.contains("string"));
    if string_allowed && types.as_ref().is_some_and(|types| types.len() == 1) {
        return None;
    }
    let raw = raw.trim();
    let digits = raw.strip_prefix(['-', '+']).unwrap_or(raw);
    let decoded = serde_json::from_str(raw)
        .ok()
        .or_else(|| python_literal(raw))?;
    // serde_json rounds integers that do not fit in 64 bits
    if decoded.is_f64() && digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let fits = types
        .as_ref()
        .is_none_or(|types| types.contains(json_type(&decoded)));
    (!string_allowed || (fits && !decoded.is_string())).then_some(decoded)
}

fn json_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(number) if number.is_f64() => "number",
        Value::Number(_) => "integer",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn named_type(name: &str) -> Option<&'static str> {
    [
        "null", "boolean", "number", "integer", "string", "array", "object",
    ]
    .into_iter()
    .find(|ty| *ty == name)
}

fn allowed_types(schema: &Value, root: &Value, refs: &mut HashMap<String, Types>) -> Types {
    let schema = schema.as_object()?;
    let mut constraints: Vec<Types> = Vec::new();
    match schema.get("type") {
        Some(Value::String(ty)) => constraints.push(named_type(ty).map(|ty| BTreeSet::from([ty]))),
        Some(Value::Array(types)) => constraints.push(Some(
            types
                .iter()
                .filter_map(Value::as_str)
                .filter_map(named_type)
                .collect(),
        )),
        _ => (),
    }
    if let Some(value) = schema.get("const") {
        constraints.push(Some(BTreeSet::from([json_type(value)])));
    }
    if let Some(values) = schema.get("enum").and_then(Value::as_array) {
        constraints.push(Some(values.iter().map(json_type).collect()));
    }
    if let Some(reference) = schema.get("$ref").and_then(Value::as_str) {
        if !refs.contains_key(reference) {
            // Ends cycles: a reference that is still being resolved allows anything
            refs.insert(reference.to_string(), None);
            let target = reference
                .strip_prefix('#')
                .and_then(|pointer| root.pointer(pointer));
            let types = target.and_then(|target| allowed_types(target, root, refs));
            refs.insert(reference.to_string(), types);
        }
        constraints.push(refs[reference].clone());
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(variants) = schema.get(key).and_then(Value::as_array) {
            let types = variants
                .iter()
                .map(|variant| allowed_types(variant, root, refs))
                .collect::<Option<Vec<_>>>();
            constraints.push(types.map(|types| types.into_iter().flatten().collect()));
        }
    }
    if let Some(parts) = schema.get("allOf").and_then(Value::as_array) {
        constraints.extend(parts.iter().map(|part| allowed_types(part, root, refs)));
    }
    constraints
        .into_iter()
        .flatten()
        .map(|mut types| {
            if types.contains("number") {
                types.insert("integer");
            }
            types
        })
        .reduce(|left, right| &left & &right)
}

fn python_literal(raw: &str) -> Option<Value> {
    let mut json = String::new();
    let mut open = Vec::new();
    let mut rest = raw;
    while let Some(ch) = rest.chars().next() {
        let mut len = ch.len_utf8();
        match ch {
            '\'' | '"' => {
                let (text, end) = python_string(rest, ch)?;
                json.push_str(&Value::from(text).to_string());
                len = end;
            }
            '[' | '{' | '(' => {
                open.push((ch, false));
                json.push(if ch == '(' { '[' } else { ch });
            }
            ']' | '}' | ')' => {
                let (opener, has_comma) = open.pop()?;
                match (opener, ch) {
                    ('[', ']') | ('{', '}') => json.push(ch),
                    // `(1)` is a number, not a tuple
                    ('(', ')') if has_comma || json.trim_end().ends_with('[') => json.push(']'),
                    _ => return None,
                }
            }
            ',' => {
                open.last_mut()?.1 = true;
                let is_trailing = rest[len..].trim_start().starts_with([']', '}', ')']);
                if json.trim_end().ends_with(['[', '{', ',']) {
                    return None;
                }
                if !is_trailing {
                    json.push(',');
                }
            }
            ':' => json.push(':'),
            _ if ch.is_ascii_whitespace() => json.push(' '),
            _ => {
                len = rest
                    .find(|ch: char| !ch.is_ascii_alphanumeric() && !"+-.".contains(ch))
                    .unwrap_or(rest.len());
                json.push_str(&python_word(&rest[..len])?);
            }
        }
        rest = &rest[len..];
    }
    serde_json::from_str(&json).ok()
}

fn python_word(word: &str) -> Option<String> {
    let text = match word {
        "True" => "true",
        "False" => "false",
        "None" => "null",
        _ => {
            let number = word.strip_prefix('+').unwrap_or(word);
            if serde_json::from_str::<Number>(number).is_ok() {
                number
            } else if number.contains('.') {
                return Some(Number::from_f64(number.parse().ok()?)?.to_string());
            } else {
                return None;
            }
        }
    };
    Some(text.to_string())
}

/// Returns the decoded string and the byte length of the quoted literal.
fn python_string(literal: &str, quote: char) -> Option<(String, usize)> {
    let mut text = String::new();
    let mut chars = literal.char_indices().skip(1);
    while let Some((idx, ch)) = chars.next() {
        match ch {
            _ if ch == quote => return Some((text, idx + ch.len_utf8())),
            '\n' => return None,
            '\\' => match chars.next()?.1 {
                'n' => text.push('\n'),
                't' => text.push('\t'),
                'r' => text.push('\r'),
                kind @ ('u' | 'U') => {
                    let width = if kind == 'u' {
                        SHORT_UNICODE_DIGITS
                    } else {
                        LONG_UNICODE_DIGITS
                    };
                    let mut code = 0;
                    for _ in 0..width {
                        code = (code << 4) | chars.next()?.1.to_digit(16)?;
                    }
                    text.push(char::from_u32(code)?);
                }
                escaped @ ('\\' | '\'' | '"') => text.push(escaped),
                _ => return None,
            },
            _ => text.push(ch),
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::{ToolCallFormat, ToolCallingMatcher, ToolChoice};
    use serde_json::json;

    fn argument(schema: Value, raw: &str) -> Value {
        let tool = serde_json::from_value(json!({
            "type": "function",
            "function": {
                "name": "run",
                "parameters": {
                    "type": "object",
                    "properties": {"v": schema},
                    "$defs": {
                        "Pose": {"type": "object"},
                        "Loop": {"anyOf": [{"$ref": "#/$defs/Loop"}, {"type": "string"}]}
                    }
                }
            }
        }))
        .unwrap();
        let format = Some(ToolCallFormat::MiniCpm5);
        let matcher =
            ToolCallingMatcher::new_with_format(ToolChoice::Auto, Some(&[tool]), format).unwrap();
        let call = format!(r#"<function name="run"><param name="v">{raw}</param></function>"#);
        let calls = matcher.get_call(&call).unwrap();
        let mut arguments: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        arguments["v"].take()
    }

    #[test]
    fn values_follow_the_declared_types() {
        let string_or_null = json!({"anyOf": [{"type": "string"}, {"type": "null"}]});
        for (schema, raw, expected) in [
            (json!({"type": "string"}), "null", json!("null")),
            (json!({"type": "string"}), " 7\n", json!(" 7\n")),
            (string_or_null.clone(), "null", json!(null)),
            (string_or_null, "7", json!("7")),
            (json!({"type": "integer"}), "7", json!(7)),
            (json!({"type": "integer"}), "2.5", json!(2.5)),
            (json!({"type": "integer"}), "seven", json!("seven")),
            (json!({"type": "integer"}), "null", json!(null)),
            (json!({"type": "number"}), "+.5", json!(0.5)),
            (json!({"type": "boolean"}), "true", json!(true)),
            (json!({"type": "boolean"}), "False", json!(false)),
            (json!({"type": "boolean"}), "yes", json!("yes")),
            (json!({"type": ["integer", "null"]}), "7", json!(7)),
            (json!({"type": ["integer", "null"]}), "None", json!(null)),
            (json!({"type": ["string", "integer"]}), "7", json!(7)),
            (json!({"type": ["string", "integer"]}), "7.5", json!("7.5")),
            (json!({"type": ["string", "number"]}), "7", json!(7)),
            (json!({"enum": ["1", "2"]}), "1", json!("1")),
            (json!({"const": 1}), "1", json!(1)),
            (json!({"$ref": "#/$defs/Pose"}), "{'x': 1}", json!({"x": 1})),
            (json!({"$ref": "#/$defs/Loop"}), "[1]", json!([1])),
            (
                json!({"allOf": [{"type": ["string", "integer"]}, {"type": "string"}]}),
                "7",
                json!("7"),
            ),
            (json!({}), "null", json!(null)),
            (json!({"type": ["string", "null"]}), "null", json!(null)),
            (json!({}), "[1, 2]", json!([1, 2])),
            (json!({}), "plain text", json!("plain text")),
        ] {
            assert_eq!(argument(schema.clone(), raw), expected, "{schema} {raw}");
        }
    }

    #[test]
    fn integers_too_large_for_json_numbers_stay_text() {
        for raw in ["123456789012345678901234", "-123456789012345678901234"] {
            assert_eq!(argument(json!({"type": "integer"}), raw), json!(raw));
        }
    }

    #[test]
    fn unicode_escapes_in_array_arguments() {
        let array = json!({"type": "array"});
        let raw = r"['caf\u00e9', '\U0001F680', 'e\u0301', '\\u5317']";
        assert_eq!(argument(json!({"type": "string"}), raw), json!(raw));
        assert_eq!(
            argument(array.clone(), raw),
            json!(["caf\u{e9}", "\u{1f680}", "e\u{301}", r"\u5317"])
        );
        assert_eq!(
            argument(array.clone(), r#"["\ud83d\ude80"]"#),
            json!(["\u{1f680}"])
        );
        for invalid in [
            r"['\u123']",
            r"['\u12zz']",
            r"['\ud800']",
            r"['\U00110000']",
        ] {
            assert_eq!(argument(array.clone(), invalid), json!(invalid));
        }
    }

    #[test]
    fn python_literals_are_decoded() {
        for (raw, expected) in [
            (
                r#"['a', "it's", 'say "hi"\n']"#,
                json!(["a", "it's", "say \"hi\"\n"]),
            ),
            (
                "{'on': True, 'off': False, 'none': None, }",
                json!({"on": true, "off": false, "none": null}),
            ),
            ("[(1, 2), (3 , ), ( )]", json!([[1, 2], [3], []])),
            ("[-1.5, 1e3, 5.]", json!([-1.5, 1000.0, 5.0])),
            ("['\u{5317}, [x]']", json!(["\u{5317}, [x]"])),
        ] {
            assert_eq!(python_literal(raw), Some(expected), "{raw}");
        }
    }

    #[test]
    fn other_python_code_stays_text() {
        for raw in [
            "[a, b]",
            "(1)",
            "[1, 2)",
            "[ ,]",
            "[1,,2]",
            "1, 2",
            "['a' 'b']",
            "['a",
            "f('x')",
            r"['\x41']",
            "[1 2]",
            "{'a'}",
            "nan",
            "-inf",
            "",
        ] {
            assert_eq!(python_literal(raw), None, "{raw}");
        }
        assert_eq!(python_literal(&"[".repeat(100_000)), None);
        assert_eq!(
            python_literal(&format!("{}{}", "[".repeat(1000), "]".repeat(1000))),
            None
        );
    }

    #[test]
    fn entities_are_decoded_only_in_valid_xml_text() {
        for (raw, expected) in [
            ("1 &lt; 2 &amp;&amp; 3 &gt; 2", "1 < 2 && 3 > 2"),
            ("&quot;a&apos; &#65;&#x42; &amp;lt;", "\"a' AB &lt;"),
            ("a & b &lt; c", "a & b &lt; c"),
            ("<p>1 &lt; 2</p>", "<p>1 &lt; 2</p>"),
            ("&nbsp; &lt;", "&nbsp; &lt;"),
            ("&#+65;", "&#+65;"),
            ("<![CDATA[&lt;]]>", "&lt;"),
        ] {
            assert_eq!(argument(json!({"type": "string"}), raw), json!(expected));
        }
    }
}
