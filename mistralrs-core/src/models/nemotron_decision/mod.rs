mod packed;
mod prompt;
mod scoring;
use crate::{
    decision::{DecisionModelConfig, DecisionResponse, DecisionUsage},
    paged_attention::{ModelConfigLike, ModelConfigMetadata},
    pipeline::{
        DecisionForwardContext, EitherCache, InputsProcessorValidationError, IsqModel,
        ModelForwardContext, MultimodalModel, NormalModel,
    },
    sequence::Sequence,
};

use candle_core::{Device, Tensor};
use std::{any::Any, collections::HashMap, sync::Arc};

use anyhow::{ensure, Context, Result};
use serde::Deserialize;

#[derive(Deserialize)]
pub(crate) struct Config {
    pub decision: DecisionConfig,
    pub decision_template: String,
    #[serde(flatten)]
    pub backbone: super::mistral::Config,
}

#[derive(Deserialize)]
pub(crate) struct DecisionConfig {
    labels: HashMap<String, Vec<String>>,
    temperature: HashMap<String, f64>,
    noul_options: [String; 2],
    max_questions: usize,
    max_candidates_per_read: usize,
    pub(crate) max_input_tokens: usize,
    readout_token_id: u32,
    state_end_token_id: u32,
}

impl Config {
    pub fn parse(json: &str) -> Result<Self> {
        let config: Self = serde_json::from_str(json)?;
        let d = &config.decision;
        for kind in ["choice", "score", "noul"] {
            ensure!(
                d.labels.get(kind).is_some_and(|v| v.len() >= 2)
                    && d.temperature
                        .get(kind)
                        .is_some_and(|v| v.is_finite() && *v > 0.),
                "Invalid decision settings for {kind}"
            );
        }
        ensure!(
            d.readout_token_id != d.state_end_token_id && d.noul_options == ["false", "true"],
            "Invalid Nemotron decision tokens or boolean options"
        );
        ensure!(
            config.backbone.sliding_window.is_none()
                && config.backbone.quantization_config.is_none(),
            "Expected a full-attention Nemotron Decision BF16 checkpoint"
        );
        Ok(config)
    }
}

pub(crate) struct Model {
    pub backbone: super::mistral::Model,
    pub config: Config,
}
impl IsqModel for Model {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        self.backbone.residual_tensors()
    }
}
impl crate::speculative::SpeculativeTargetMixin for Model {}
impl crate::block_diffusion::BlockDiffusionMixin for Model {}
impl crate::amoe::AnyMoeBaseModelMixin for Model {}

impl MultimodalModel for Model {
    fn forward(
        &self,
        _: &Tensor,
        _: Option<Tensor>,
        _: Box<dyn Any>,
        _: &mut ModelForwardContext<'_>,
    ) -> candle_core::Result<Tensor> {
        candle_core::bail!("Use a decision request for Nemotron Decision")
    }
    fn forward_decision(
        &self,
        seq: &mut Sequence,
        ctx: DecisionForwardContext<'_>,
    ) -> Result<DecisionResponse> {
        let req = seq.decision.as_ref().context("Missing decision request")?;
        let (state, questions) = self
            .config
            .prepare(req, ctx.tokenizer)
            .map_err(|error| InputsProcessorValidationError(error.to_string()))?;
        let size = req.set_size.unwrap_or(1);
        let mut answers = indexmap::IndexMap::new();
        let mut input_tokens = 0;
        for group in questions.chunks(size) {
            if seq.responder().is_closed() {
                break;
            }
            let candidates: usize = group.iter().map(|q| q.candidates.len()).sum();
            let length = state.len() + group.iter().map(|q| q.ids.len()).sum::<usize>();
            if length > self.max_seq_len()
                || candidates > self.config.decision.max_candidates_per_read
            {
                return Err(InputsProcessorValidationError(format!(
                    "Decision read needs {length} tokens and {candidates} options. Limits are {} tokens and {} options per read. Reduce set_size or input length.",
                    self.max_seq_len(), self.config.decision.max_candidates_per_read
                )).into());
            }
            let read = packed::Read::new(&state, group, size > 1)?;
            let logits = self.backbone.decision_logits(
                &read.ids,
                &read.positions,
                &read.marks,
                |q, k, v, p| read.attention(q, k, v, p),
            )?;
            for (question, row) in group.iter().zip(logits.to_vec2::<f32>()?) {
                answers.insert(question.name.to_owned(), question.answer(&row)?);
            }
            input_tokens += length;
        }
        Ok(DecisionResponse {
            answers,
            usage: DecisionUsage {
                input_tokens,
                output_tokens: 0,
            },
        })
    }
    fn device(&self) -> &Device {
        self.backbone.device()
    }
    fn cache(&self) -> &EitherCache {
        self.backbone.cache()
    }
    fn max_seq_len(&self) -> usize {
        self.config
            .decision
            .max_input_tokens
            .min(self.backbone.max_seq_len())
    }
    fn config(&self) -> &ModelConfigMetadata {
        self.backbone.config()
    }
    fn model_config(&self) -> Arc<dyn ModelConfigLike + Send + Sync> {
        Arc::new(DecisionModelConfig(Arc::new(self.config().clone())))
    }
    fn default_model_specific_args(&self, _: &Tensor) -> Box<dyn Any> {
        Box::new(())
    }
}
