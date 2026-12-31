use anyhow::Result;
use candle_core::DType;
use mistralrs_quant::ShardedVarBuilder;
use regex::Regex;
use std::{borrow::Cow, fmt::Debug, sync::Arc};

use super::{
    ActivationModelConfig, AutoDeviceMapParams, AutoDeviceMapQuantization, DeviceMappedModelLoader,
    MistralLoader, MultimodalModel, MultimodalModelLoader, NormalLoadingMetadata,
};
use crate::{
    decision::DecisionModelConfig,
    matformer::MatformerSliceConfig,
    models::{
        mistral,
        nemotron_decision::{Config, Model},
    },
    paged_attention::{AttentionImplementation, ModelConfigLike},
    pipeline::{
        isq::IsqModelLoader, BasicProcessor, Modalities, MultimodalPromptPrefixer, Processor,
        SupportedModality,
    },
    vision_models::{preprocessor_config::PreProcessorConfig, processor_config::ProcessorConfig},
};

pub struct NemotronDecisionLoader;
impl MultimodalPromptPrefixer for NemotronDecisionLoader {}
impl MultimodalModelLoader for NemotronDecisionLoader {
    fn runtime_config<'a>(&self, config: &'a str, limit: Option<usize>) -> Result<Cow<'a, str>> {
        let mut v: serde_json::Value = serde_json::from_str(config)?;
        let max = Config::parse(config)?.decision.max_input_tokens;
        v["max_position_embeddings"] = max.min(limit.unwrap_or(max)).into();
        Ok(Cow::Owned(serde_json::to_string(&v)?))
    }
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        metadata: NormalLoadingMetadata,
        attention: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        let cfg = Config::parse(config)?;
        let backbone = mistral::Model::new(
            &cfg.backbone,
            vb,
            self.is_gptx_for(config, &metadata)?,
            metadata,
            attention,
        )?;
        Ok(Box::new(Model {
            backbone,
            config: cfg,
        }))
    }
    fn is_gptx(&self, _: &str) -> bool {
        true
    }
    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(serde_json::from_str::<mistral::Config>(config)?))
    }
    fn get_processor(
        &self,
        _: &str,
        _: Option<ProcessorConfig>,
        _: PreProcessorConfig,
        _: Option<u32>,
    ) -> Arc<dyn Processor + Send + Sync> {
        Arc::new(BasicProcessor)
    }
    fn supports_paged_attention(&self, _: &str) -> bool {
        false
    }
    fn prefixer(&self, _: &str) -> Arc<dyn MultimodalPromptPrefixer> {
        Arc::new(Self)
    }
    fn modalities(&self, _: &str) -> Result<Modalities> {
        Ok(Modalities {
            input: vec![SupportedModality::Text],
            output: vec![SupportedModality::Decision],
        })
    }
}
impl IsqModelLoader for NemotronDecisionLoader {
    fn promoted_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        MistralLoader.promoted_isq_predicates(config)
    }
    fn isq_layer_regexes(&self, config: &str) -> Result<Vec<Regex>> {
        MistralLoader.isq_layer_regexes(config)
    }
    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        MistralLoader.immediate_isq_predicates(config)
    }
}

impl DeviceMappedModelLoader for NemotronDecisionLoader {
    fn activation_model_config(&self, config: &str) -> Result<ActivationModelConfig> {
        Ok(ActivationModelConfig {
            custom_prefill_mask: true,
            ..MistralLoader.activation_model_config(config)?
        })
    }

    fn mapped_max_act_size_elems(
        &self,
        config: &str,
        params: &AutoDeviceMapParams,
    ) -> Result<usize> {
        MistralLoader.mapped_max_act_size_elems(
            config,
            &AutoDeviceMapParams::Text {
                max_seq_len: params.max_seq_len(),
                max_batch_size: 1,
            },
        )
    }
    fn non_mapped_max_act_size_elems(&self, _: &str, _: &AutoDeviceMapParams) -> Result<usize> {
        Ok(0)
    }
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: usize,
        quantization: Option<&AutoDeviceMapQuantization<'_>>,
        matformer: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        MistralLoader.non_mapped_size_in_bytes(
            config,
            dtype,
            weight_pack_factor,
            quantization,
            matformer,
        )
    }
    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: usize,
        matformer: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        MistralLoader.layer_sizes_in_bytes(config, dtype, weight_pack_factor, matformer)
    }

    fn num_layers(&self, config: &str) -> Result<usize> {
        MistralLoader.num_layers(config)
    }
    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        Ok(Box::new(DecisionModelConfig(
            MistralLoader.model_config(config)?,
        )))
    }
}
