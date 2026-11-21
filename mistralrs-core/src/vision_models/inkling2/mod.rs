#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

mod config;
mod drafter;
mod inputs_processor;
mod speculative;
mod text;
mod vision;

use std::{
    collections::hash_map::DefaultHasher,
    hash::{Hash, Hasher},
    sync::{Arc, Mutex},
};

use candle_core::{DType, Device, Result, Tensor, D};
use mistralrs_quant::{NonZeroOp, ShardedVarBuilder};
use text::TextModel;
use vision::VisionModel;

use crate::{
    amoe::AnyMoeBaseModelMixin,
    paged_attention::{
        encoder_cache::{CacheModality, EncoderCacheBatchLookup, EncoderCacheManager},
        AttentionImplementation, ModelConfigLike, ModelConfigMetadata,
    },
    pipeline::{
        EitherCache, IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata,
    },
    utils::unvarbuilder::UnVarBuilder,
};

pub(crate) use config::{Config, PagedKvConfig};
pub(crate) use inputs_processor::Inkling2Processor;
pub(crate) use text::ATTENTION_CHUNK_ELEMS;

const ENCODER_CACHE_ENTRIES: usize = 32;

pub struct Inkling2Model {
    text: TextModel,
    vision: Option<VisionModel>,
    paged_config: Arc<PagedKvConfig>,
    image_token_id: usize,
    encoder_cache: Arc<Mutex<EncoderCacheManager>>,
    speculation: Option<speculative::Speculation>,
}

pub struct Inkling2SpecificArgs {
    // (rows, cols) per image in language model tokens, matching `pixel_values`.
    pub grids: Vec<(usize, usize)>,
    // Content hash per image; empty disables the encoder cache.
    pub image_hashes: Vec<u64>,
}

impl Inkling2Model {
    pub fn new(
        config: &Config,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let vb = vb.pp("model");
        let vision = config
            .vision_config
            .as_ref()
            .map(|vision_config| {
                VisionModel::new(
                    vision_config,
                    config.text_config.hidden_size,
                    vb.pp("visual")
                        .without_lora_registry()
                        .set_device(normal_loading_metadata.real_device.clone()),
                )
            })
            .transpose()?;
        let text = TextModel::new(
            &config.text_config,
            vb.pp("llm"),
            normal_loading_metadata,
            matches!(attention_mechanism, AttentionImplementation::PagedAttention),
        )?;
        let speculation = match (&config.mtp_config, &config.mtp_weights) {
            _ if !config.mtp => None,
            (Some(drafter_config), Some(weights)) => Some(speculative::Speculation::load(
                drafter_config,
                weights,
                &text,
            )?),
            _ => candle_core::bail!(
                "`--mtp` needs an `mtp_config` and an `mtp.safetensors` next to the Inkling2 config"
            ),
        };
        Ok(Self {
            text,
            vision,
            paged_config: Arc::new(PagedKvConfig::new(&config.text_config)),
            image_token_id: config.image_token_id,
            encoder_cache: Arc::new(Mutex::new(EncoderCacheManager::new(ENCODER_CACHE_ENTRIES))),
            speculation,
        })
    }

    fn merge_image_features(
        &self,
        input_ids: &Tensor,
        input_embeds: Tensor,
        image_features: &Tensor,
    ) -> Result<Tensor> {
        let hidden = input_embeds.dim(D::Minus1)?;
        let positions = input_ids
            .eq(self.image_token_id as f64)?
            .flatten_all()?
            .to_dtype(DType::U32)?
            .nonzero()?
            .squeeze(1)?;
        if positions.dim(0)? != image_features.dim(0)? {
            candle_core::bail!(
                "Inkling2 image features and image tokens do not match, tokens: {}, features: {}",
                positions.dim(0)?,
                image_features.dim(0)?
            );
        }
        let shape = input_embeds.shape().clone();
        let flat = input_embeds.reshape(((), hidden))?;
        let delta = (image_features - flat.index_select(&positions, 0)?)?;
        flat.index_add(&positions, &delta, 0)?.reshape(shape)
    }
}

impl Inkling2Model {
    // One feature row per image token, reusing cached tower outputs for repeated images.
    fn encode_images(
        &self,
        pixel_values: &Tensor,
        grids: &[(usize, usize)],
        hashes: &[u64],
    ) -> Result<Tensor> {
        let Some(vision) = &self.vision else {
            candle_core::bail!("This Inkling2 model was loaded without a vision tower");
        };
        let tokens = grids
            .iter()
            .map(|(rows, cols)| rows * cols)
            .collect::<Vec<_>>();
        let keys = if hashes.len() == grids.len() {
            hashes
                .iter()
                .zip(grids)
                .map(|(hash, grid)| {
                    let mut hasher = DefaultHasher::new();
                    (hash, grid).hash(&mut hasher);
                    hasher.finish()
                })
                .collect()
        } else {
            Vec::new()
        };
        let mut lookup = if !keys.is_empty() {
            EncoderCacheBatchLookup::lookup_validated(
                CacheModality::Image,
                &keys,
                &self.encoder_cache,
                |i, outputs| outputs.len() == 1 && outputs[0].dims().first() == Some(&tokens[i]),
            )
        } else {
            EncoderCacheBatchLookup::uncached(grids.len())
        };
        if !lookup.miss_groups().is_empty() {
            let offsets = tokens
                .iter()
                .scan(0, |offset, count| {
                    let start = *offset;
                    *offset += count;
                    Some(start)
                })
                .collect::<Vec<_>>();
            let misses = lookup
                .miss_groups()
                .iter()
                .map(|group| group[0])
                .collect::<Vec<_>>();
            let pixels = misses
                .iter()
                .map(|&i| pixel_values.narrow(0, offsets[i], tokens[i]))
                .collect::<Result<Vec<_>>>()?;
            let miss_grids = misses.iter().map(|&i| grids[i]).collect::<Vec<_>>();
            let features = vision.forward(&Tensor::cat(&pixels, 0)?, &miss_grids)?;
            let mut offset = 0;
            let mut cache = self.encoder_cache.lock().expect("encoder cache poisoned");
            for (miss, &index) in misses.iter().enumerate() {
                let outputs = vec![features.narrow(0, offset, tokens[index])?];
                offset += tokens[index];
                if let Some(&key) = keys.get(index) {
                    cache.insert(CacheModality::Image, key, outputs.clone());
                }
                lookup.resolve_miss(miss, outputs);
            }
        }
        let features = lookup
            .into_outputs()?
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();
        Tensor::cat(&features, 0)
    }
}

impl IsqModel for Inkling2Model {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let uvb_model = uvb.pp("model");
        uvb_model.pp("llm").extend(self.text.residual_tensors());
        if let Some(vision) = &self.vision {
            uvb_model.pp("visual").extend(vision.residual_tensors());
        }
        uvb.to_safetensors()
    }
}

impl crate::block_diffusion::BlockDiffusionMixin for Inkling2Model {}
impl AnyMoeBaseModelMixin for Inkling2Model {}

impl MultimodalModel for Inkling2Model {
    fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        model_specific_args: Box<dyn std::any::Any>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let Inkling2SpecificArgs {
            grids,
            image_hashes,
        } = *model_specific_args
            .downcast()
            .expect("Cannot downcast into `Inkling2SpecificArgs`");
        let mut input_embeds = self.text.embed(input_ids)?;
        if let Some(pixel_values) = pixel_values {
            let image_features = self
                .encode_images(&pixel_values, &grids, &image_hashes)?
                .to_device(input_embeds.device())?
                .to_dtype(input_embeds.dtype())?;
            input_embeds = self.merge_image_features(input_ids, input_embeds, &image_features)?;
        }
        self.text.forward_embeds(input_embeds, ctx)
    }

    fn device(&self) -> &Device {
        self.text.device()
    }

    fn encoder_cache(&self) -> Option<&Mutex<EncoderCacheManager>> {
        Some(&self.encoder_cache)
    }

    fn cache(&self) -> &EitherCache {
        self.text.cache()
    }

    fn max_seq_len(&self) -> usize {
        self.text.max_seq_len()
    }

    fn config(&self) -> &ModelConfigMetadata {
        self.text.config()
    }

    fn model_config(&self) -> Arc<dyn ModelConfigLike + Send + Sync> {
        self.paged_config.clone()
    }

    #[cfg(feature = "cuda")]
    fn supports_cuda_decode_graphs(&self) -> bool {
        self.text.supports_decode_graphs()
    }

    #[cfg(feature = "cuda")]
    fn supports_cuda_decode_graphs_for_args(
        &self,
        model_specific_args: &dyn std::any::Any,
    ) -> bool {
        self.supports_cuda_decode_graphs()
            && model_specific_args
                .downcast_ref::<Inkling2SpecificArgs>()
                .is_some_and(|args| args.grids.is_empty())
    }

    fn default_model_specific_args(&self, _input_ids: &Tensor) -> Box<dyn std::any::Any> {
        Box::new(Inkling2SpecificArgs {
            grids: Vec::new(),
            image_hashes: Vec::new(),
        })
    }

    fn supports_mixed_media_batches(&self) -> bool {
        true
    }
}
