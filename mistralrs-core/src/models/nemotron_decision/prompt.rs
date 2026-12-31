use super::Config;
use crate::decision::{DecisionInstructions, DecisionQuestion, DecisionRequest};
use anyhow::{bail, ensure, Context, Result};
use serde::Serialize;
use serde_json::{json, Value};
use std::io::{self, Write};
use tokenizers::Tokenizer;

pub(super) struct Question<'a> {
    pub name: &'a str,
    pub source: &'a DecisionQuestion,
    pub ids: Vec<u32>,
    pub candidates: Vec<u32>,
    pub temperature: f64,
}

// The trained template uses Python json.dumps separators, including inside nested state.
struct Spaced;
impl serde_json::ser::Formatter for Spaced {
    fn begin_array_value<W: ?Sized + Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        if !first {
            w.write_all(b", ")?;
        }
        Ok(())
    }
    fn begin_object_key<W: ?Sized + Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        self.begin_array_value(w, first)
    }
    fn begin_object_value<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        w.write_all(b": ")
    }
}
fn dump(value: &impl Serialize) -> Result<String> {
    let mut bytes = Vec::new();
    value.serialize(&mut serde_json::Serializer::with_formatter(
        &mut bytes, Spaced,
    ))?;
    Ok(String::from_utf8(bytes)?)
}

#[derive(Serialize)]
struct OptionText<'a> {
    code: &'a str,
    label: String,
    meaning: Value,
}

fn options(q: &DecisionQuestion) -> Result<(&'static str, Vec<(String, Value)>)> {
    Ok(match q {
        DecisionQuestion::Noul { criteria, .. } => {
            if let Some(c) = criteria {
                ensure!(
                    c.keys().all(|k| matches!(k.as_str(), "false" | "true")),
                    "Expected false and true criteria"
                );
            }
            (
                "noul",
                [
                    ("false", "No, the condition does not hold."),
                    ("true", "Yes, the condition holds."),
                ]
                .into_iter()
                .map(|(k, v)| {
                    (
                        k.to_owned(),
                        criteria
                            .as_ref()
                            .and_then(|c| c.get(k))
                            .cloned()
                            .unwrap_or_else(|| json!(v)),
                    )
                })
                .collect(),
            )
        }
        DecisionQuestion::Choice {
            criteria,
            multiple: false,
            ..
        } => {
            ensure!(
                criteria.len() >= 2 && criteria.keys().all(|key| !key.is_empty()),
                "Expected at least two named choices"
            );
            (
                "choice",
                criteria
                    .iter()
                    .map(|(k, v)| (k.clone(), json!(v)))
                    .collect(),
            )
        }
        DecisionQuestion::Score { criteria, .. } => (
            "score",
            criteria
                .iter()
                .enumerate()
                .map(|(i, v)| (i.to_string(), json!(v)))
                .collect(),
        ),
        _ => bail!("Nemotron supports noul, single choice and score questions"),
    })
}

impl Config {
    pub(super) fn prepare<'a>(
        &self,
        request: &'a DecisionRequest,
        tokenizer: &Tokenizer,
    ) -> Result<(Vec<u32>, Vec<Question<'a>>)> {
        request.validate()?;
        let d = &self.decision;
        ensure!(
            request.media.is_empty(),
            "Nemotron only accepts text and JSON"
        );
        ensure!(
            request.questions.len() <= d.max_questions,
            "Too many questions"
        );
        let env = minijinja::Environment::new();
        let template = env.template_from_str(&self.decision_template)?;
        let encode = |text: &str| -> Result<Vec<u32>> {
            Ok(tokenizer
                .encode(text, false)
                .map_err(anyhow::Error::msg)?
                .get_ids()
                .to_vec())
        };
        let render = |part: &str, content: String| -> Result<Vec<u32>> {
            let text = template
                .render(minijinja::context! {decision_part=>part,decision_content=>content})?;
            let ids = encode(&text)?;
            ensure!(
                !ids.contains(&d.state_end_token_id),
                "Reserved state separator in request"
            );
            Ok(ids)
        };
        let mut state = render("state", format!("{{\"state\": {}", dump(&request.state)?))?;
        ensure!(
            !state.contains(&d.readout_token_id),
            "Reserved mask in state"
        );
        state.push(d.state_end_token_id);
        let mut questions = Vec::new();
        for (name, source) in &request.questions {
            let DecisionInstructions::Text(text) = source.instructions() else {
                bail!("Expected text instructions")
            };
            let (kind, entries) = options(source)?;
            let codes = d.labels[kind]
                .get(..entries.len())
                .context("Too many options")?;
            let mut candidates = Vec::new();
            let mut options = Vec::new();
            for (code, (label, meaning)) in codes.iter().zip(entries) {
                let tokens = encode(code)?;
                ensure!(
                    tokens.len() == 1 && !candidates.contains(&tokens[0]),
                    "Invalid option code {code}"
                );
                candidates.push(tokens[0]);
                options.push(OptionText {
                    code,
                    label,
                    meaning,
                });
            }
            let ids = render(
                "question",
                format!(
                    ", \"question\": {}, \"options\": {}}}",
                    dump(text)?,
                    dump(&options)?
                ),
            )?;
            ensure!(
                ids.last() == Some(&d.readout_token_id)
                    && !ids[..ids.len() - 1].contains(&d.readout_token_id),
                "Expected a single trailing mask"
            );
            ensure!(
                state.len() + ids.len() <= d.max_input_tokens,
                "Question {name} exceeds the context limit"
            );
            questions.push(Question {
                name,
                source,
                ids,
                candidates,
                temperature: d.temperature[kind],
            });
        }
        Ok((state, questions))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_json_keeps_order_null_and_spaces() -> Result<()> {
        let q: DecisionQuestion = serde_json::from_str(
            r#"{"type":"choice","instructions":"Pick","criteria":{"z":"a,b","a":null}}"#,
        )?;
        let (_, entries) = options(&q)?;
        assert_eq!(
            entries,
            vec![("z".into(), json!("a,b")), ("a".into(), Value::Null)]
        );
        assert_eq!(
            dump(&json!({"key":["a,b",null]}))?,
            r#"{"key": ["a,b", null]}"#
        );
        Ok(())
    }

    #[test]
    fn rejects_multi_select_and_extraction() {
        for json in [
            r#"{"type":"choice","instructions":"Pick","criteria":{"a":null,"b":null},"multiple":true}"#,
            r#"{"type":"text","instructions":"Extract"}"#,
        ] {
            assert!(options(&serde_json::from_str(json).unwrap()).is_err());
        }
    }
}
