#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::sync::{Arc, Mutex};

use crate::{
    amoe::{AnyMoeBaseModelMixin, MlpLayer},
    layers::{self, Activation, RmsNorm},
    models,
    ops::SplitOp,
    paged_attention::{
        encoder_cache::{CacheModality, EncoderCacheManager},
        AttentionImplementation, ModelConfigMetadata,
    },
    pipeline::{
        EitherCache, IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata,
        NormalModel,
    },
    utils::unvarbuilder::UnVarBuilder,
    vision_models::multimodal_layout::{
        MultimodalEncoderKey, MultimodalEncoderOutputs, PackedMultimodalLayout,
    },
    AnyMoeConfig, AnyMoeExpertType,
};
use candle_core::{DType, Device, Result, Tensor, D};
use candle_nn::{Linear, Module};
pub(crate) use config::LightOnOcrTextConfig;
pub use config::Mistral3Config;
pub use inputs_processor::Mistral3Processor;
use mistralrs_quant::{NonZeroOp, ShardedVarBuilder};
use models::{mistral::Model as Mistral, qwen3};
use vision::Mistral3VisionModel;

mod config;
mod inputs_processor;
mod vision;

struct Mistral3PatchMerger {
    merging_layer: Linear,
    spatial_merge_size: usize,
    patch_size: usize,
}

impl Mistral3PatchMerger {
    fn new(cfg: &Mistral3Config, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            merging_layer: layers::linear_no_bias(
                cfg.vision_config.hidden_size * cfg.spatial_merge_size.pow(2),
                cfg.vision_config.hidden_size,
                vb.pp("merging_layer"),
            )?,
            spatial_merge_size: cfg.spatial_merge_size,
            patch_size: cfg.vision_config.patch_size,
        })
    }

    fn forward(&self, image_features: &Tensor, image_sizes: Vec<(u32, u32)>) -> Result<Tensor> {
        let image_sizes = image_sizes
            .iter()
            .map(|&(h, w)| (h as usize / self.patch_size, w as usize / self.patch_size))
            .collect::<Vec<_>>();

        let tokens_per_image = image_sizes.iter().map(|&(h, w)| h * w).collect::<Vec<_>>();
        let d = image_features.dim(D::Minus1)?;

        let mut permuted_tensor = Vec::new();

        for (image_index, image_tokens) in image_features
            .split(&tokens_per_image, 0)?
            .iter()
            .enumerate()
        {
            let (h, w) = image_sizes[image_index];
            let image_grid = image_tokens
                .reshape((h, w, d))?
                .permute((2, 0, 1))?
                .unsqueeze(0)?;
            // Equiv of:
            // torch.nn.functional.unfold(image_grid, kernel_size=self.spatial_merge_size, stride=self.spatial_merge_size)
            let grid = {
                // The first unfold extracts sliding windows along the height (dim=2),
                // and the second unfolds the width (dim=3).
                let patches = image_grid
                    .unfold(2, self.spatial_merge_size, self.spatial_merge_size)?
                    .unfold(3, self.spatial_merge_size, self.spatial_merge_size)?;
                // patches now has shape: (N, C, n_H, n_W, K, K) where n_H = (H - K) // K + 1 and n_W = (W - K) // K + 1

                let patches = patches.permute((0, 1, 4, 5, 2, 3))?;
                patches.contiguous()?.reshape((
                    1,
                    d * self.spatial_merge_size * self.spatial_merge_size,
                    (),
                ))?
            };
            let grid = grid
                .reshape((d * self.spatial_merge_size.pow(2), ()))?
                .t()?;
            permuted_tensor.push(grid);
        }

        let image_features = Tensor::cat(&permuted_tensor, 0)?;

        self.merging_layer.forward(&image_features)
    }
}

struct Mistral3MultiModalProjector {
    norm: RmsNorm,
    linear_1: Linear,
    linear_2: Linear,
    act: Activation,
    patch_merger: Mistral3PatchMerger,
}

impl Mistral3MultiModalProjector {
    fn new(cfg: &Mistral3Config, vb: ShardedVarBuilder) -> Result<Self> {
        let norm = RmsNorm::new(
            cfg.vision_config.hidden_size,
            cfg.text_config.rms_norm_eps,
            vb.pp("norm"),
        )?;
        // let num_feature_layers = match &cfg.vision_feature_layer {
        //     Either::Left(_) => 1,
        //     Either::Right(r) => r.len(),
        // };
        let num_feature_layers = 1;
        let linear_1 = layers::linear_b(
            cfg.vision_config.hidden_size * num_feature_layers,
            cfg.text_config.hidden_size,
            cfg.multimodal_projector_bias,
            vb.pp("linear_1"),
        )?;
        let linear_2 = layers::linear_b(
            cfg.text_config.hidden_size,
            cfg.text_config.hidden_size,
            cfg.multimodal_projector_bias,
            vb.pp("linear_2"),
        )?;
        let patch_merger = Mistral3PatchMerger::new(cfg, vb.pp("patch_merger"))?;
        Ok(Self {
            norm,
            linear_1,
            linear_2,
            act: cfg.projector_hidden_act,
            patch_merger,
        })
    }

    fn forward(&self, image_features: &Tensor, image_sizes: Vec<(u32, u32)>) -> Result<Tensor> {
        let mut hidden_states = self.norm.forward(image_features)?;
        hidden_states = self.patch_merger.forward(&hidden_states, image_sizes)?;
        hidden_states = self.linear_1.forward(&hidden_states)?.apply(&self.act)?;
        self.linear_2.forward(&hidden_states)
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();

        uvb.pp("norm").add(&self.norm);
        uvb.pp("linear_1").add(&self.linear_1);
        uvb.pp("linear_2").add(&self.linear_2);
        uvb.pp("patch_merger")
            .pp("merging_layer")
            .add(&self.patch_merger.merging_layer);

        uvb.to_safetensors()
    }
}

enum TextModel {
    Mistral(Mistral),
    Qwen3(qwen3::Model),
}

impl TextModel {
    fn normal(&self) -> &dyn NormalModel {
        match self {
            Self::Mistral(model) => model,
            Self::Qwen3(model) => model,
        }
    }

    fn normal_mut(&mut self) -> &mut dyn NormalModel {
        match self {
            Self::Mistral(model) => model,
            Self::Qwen3(model) => model,
        }
    }
}

pub struct Mistral3Model {
    text_model: TextModel,
    vision_model: Mistral3VisionModel,
    mmproj: Mistral3MultiModalProjector,
    cfg: Mistral3Config,
    encoder_cache: Arc<Mutex<EncoderCacheManager>>,
}

impl Mistral3Model {
    pub(crate) fn new(
        cfg: &Mistral3Config,
        lightonocr_text: Option<qwen3::Config>,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let non_text_vb = vb.clone().without_lora_registry();
        let (vision_vb, projector_vb) = if lightonocr_text.is_some() {
            let vb = non_text_vb.pp("model");
            (vb.pp("vision_encoder"), vb.pp("vision_projection"))
        } else {
            (
                non_text_vb.pp("vision_tower"),
                non_text_vb.pp("multi_modal_projector"),
            )
        };
        let vision_model =
            Mistral3VisionModel::new(&cfg.vision_config, vision_vb, &normal_loading_metadata)?;
        let mmproj = Mistral3MultiModalProjector::new(
            cfg,
            projector_vb.set_device(normal_loading_metadata.real_device.clone()),
        )?;
        let text_model = match lightonocr_text {
            Some(mut text_cfg) => {
                if text_cfg.quantization_config.is_none() {
                    text_cfg.quantization_config = cfg.quantization_config.clone();
                }
                TextModel::Qwen3(qwen3::Model::new_inner(
                    &text_cfg,
                    vb.pp("model").pp("language_model"),
                    vb.pp("lm_head"),
                    is_gptx,
                    normal_loading_metadata,
                    attention_mechanism,
                )?)
            }
            None => TextModel::Mistral(Mistral::new(
                &cfg.text_config,
                vb.pp("language_model"),
                is_gptx,
                normal_loading_metadata,
                attention_mechanism,
            )?),
        };

        // For get_image_features, assuming this for best efficiency.
        assert_eq!(cfg.vision_feature_layer, -1);

        Ok(Self {
            vision_model,
            text_model,
            mmproj,
            cfg: cfg.clone(),
            encoder_cache: Arc::new(Mutex::new(EncoderCacheManager::new(32))),
        })
    }

    fn get_image_features(
        &self,
        image_features: &Tensor,
        image_sizes: Vec<(u32, u32)>,
    ) -> Result<Tensor> {
        let image_outputs = self
            .vision_model
            .forward(image_features, image_sizes.clone())?;
        let selected_image_feature = image_outputs;
        self.mmproj
            .forward(&selected_image_feature.squeeze(0)?, image_sizes)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        image_hashes: &[u64],
        image_sizes: Option<Vec<(u32, u32)>>,
        packed_layout: Option<&PackedMultimodalLayout>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let mut input_embeds = match &self.text_model {
            TextModel::Mistral(model) => model.get_input_embeddings(input_ids)?,
            TextModel::Qwen3(model) => model.get_input_embeddings(input_ids)?,
        };

        if let Some(pixel_values) = pixel_values {
            let special_image_mask = input_ids
                .eq(self.cfg.image_token_index as f64)?
                .unsqueeze(D::Minus1)?
                .broadcast_as(input_embeds.shape().clone())?
                .to_dtype(DType::U32)?;
            let mask_flat = special_image_mask.flatten_all()?;
            // Nonzero before vision model to allow async processing all the way through logits.
            let indices = mask_flat.nonzero()?.squeeze(1)?;

            let image_sizes = image_sizes.unwrap();
            let dtype = self.vision_model.dtype();
            let pixel_values = pixel_values.to_dtype(dtype)?;

            // Per-image caching (Mistral3 has variable patch counts per image).
            let n_images = image_hashes.len();
            let (image_features, per_image_features) = if n_images > 0 {
                let mut per_image: Vec<Tensor> = Vec::with_capacity(n_images);
                let mut miss_indices = Vec::new();
                {
                    let mut guard = self
                        .encoder_cache
                        .lock()
                        .expect("encoder cache lock poisoned");
                    for (i, &hash) in image_hashes.iter().enumerate() {
                        if let Some(cached) = guard.get(CacheModality::Image, hash) {
                            per_image.push(cached[0].clone());
                        } else {
                            per_image.push(Tensor::zeros(
                                1,
                                candle_core::DType::F32,
                                pixel_values.device(),
                            )?);
                            miss_indices.push(i);
                        }
                    }
                }
                if !miss_indices.is_empty() {
                    // Encode only misses, one at a time (variable resolution).
                    for &idx in &miss_indices {
                        let single_pv = pixel_values.get(idx)?.unsqueeze(0)?;
                        let single_size = vec![image_sizes[idx]];
                        let feats = self.get_image_features(&single_pv, single_size)?;
                        {
                            let mut guard = self
                                .encoder_cache
                                .lock()
                                .expect("encoder cache lock poisoned");
                            guard.insert(
                                CacheModality::Image,
                                image_hashes[idx],
                                vec![feats.clone()],
                            );
                        }
                        per_image[idx] = feats;
                    }
                }
                (Tensor::cat(&per_image, 0)?, Some(per_image))
            } else {
                (self.get_image_features(&pixel_values, image_sizes)?, None)
            };

            if let Some(layout) = packed_layout {
                let per_image_features = per_image_features.ok_or_else(|| {
                    candle_core::Error::msg(
                        "packed Mistral 3 input requires per-image encoder outputs",
                    )
                })?;
                let encoder_outputs = image_hashes
                    .iter()
                    .copied()
                    .zip(per_image_features)
                    .map(|(hash, output)| {
                        (
                            MultimodalEncoderKey {
                                kind: crate::paged_attention::block_hash::MultimodalKind::Image,
                                hash,
                            },
                            vec![output],
                        )
                    })
                    .collect::<MultimodalEncoderOutputs>();
                input_embeds = layout.splice_embeddings(&input_embeds, &encoder_outputs)?;
            } else {
                let mut x_flat = input_embeds.flatten_all()?;
                let src_flat = image_features.flatten_all()?;
                let current_vals = x_flat.gather(&indices, 0)?;
                let diff = (src_flat - current_vals)?;
                x_flat = x_flat.scatter_add(&indices, &diff, 0)?;
                input_embeds = x_flat.reshape(input_embeds.shape())?;
            }
        }

        match &self.text_model {
            TextModel::Mistral(model) => model.forward_embeds(input_ids, input_embeds, ctx),
            TextModel::Qwen3(model) => model.forward_embeds(input_ids, input_embeds, ctx),
        }
    }
}

impl IsqModel for Mistral3Model {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let (vision, projector) = match &self.text_model {
            TextModel::Mistral(model) => {
                uvb.pp("language_model").extend(model.residual_tensors());
                (uvb.pp("vision_tower"), uvb.pp("multi_modal_projector"))
            }
            TextModel::Qwen3(model) => {
                let uvb = uvb.pp("model");
                model.add_residual_tensors(&uvb.pp("language_model"));
                (uvb.pp("vision_encoder"), uvb.pp("vision_projection"))
            }
        };
        vision.extend(self.vision_model.residual_tensors());
        projector.extend(self.mmproj.residual_tensors());

        uvb.to_safetensors()
    }
}

#[derive(Default)]
pub struct Mistral3SpecificArgs {
    pub image_sizes: Option<Vec<(u32, u32)>>,
    pub image_hashes: Vec<u64>,
    pub(crate) packed_layout: Option<PackedMultimodalLayout>,
}

impl crate::speculative::SpeculativeTargetMixin for Mistral3Model {}

impl crate::block_diffusion::BlockDiffusionMixin for Mistral3Model {}

impl MultimodalModel for Mistral3Model {
    fn supports_packed_prefill(&self) -> bool {
        true
    }

    fn supports_mixed_media_batches(&self) -> bool {
        true
    }

    fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        model_specific_args: Box<dyn std::any::Any>,
        ctx: &mut crate::pipeline::ModelForwardContext<'_>,
    ) -> candle_core::Result<Tensor> {
        let Mistral3SpecificArgs {
            image_sizes,
            image_hashes,
            packed_layout,
        } = *model_specific_args
            .downcast()
            .expect("Cannot downcast into `Mistral3SpecificArgs`");
        self.forward(
            input_ids,
            pixel_values,
            &image_hashes,
            image_sizes,
            packed_layout.as_ref(),
            ctx,
        )
    }
    fn default_model_specific_args(&self, _input_ids: &Tensor) -> Box<dyn std::any::Any> {
        Box::new(Mistral3SpecificArgs::default())
    }
    fn cache(&self) -> &EitherCache {
        self.text_model.normal().cache()
    }
    fn device(&self) -> &Device {
        self.text_model.normal().device()
    }
    fn max_seq_len(&self) -> usize {
        self.text_model.normal().max_seq_len()
    }
    fn config(&self) -> &ModelConfigMetadata {
        self.text_model.normal().config()
    }
    fn encoder_cache(&self) -> Option<&Mutex<EncoderCacheManager>> {
        Some(&self.encoder_cache)
    }
    fn encoder_cache_counters(
        &self,
    ) -> Option<(
        Arc<std::sync::atomic::AtomicUsize>,
        Arc<std::sync::atomic::AtomicUsize>,
    )> {
        Some(
            self.encoder_cache
                .lock()
                .expect("encoder cache poisoned")
                .counters(),
        )
    }
}

impl AnyMoeBaseModelMixin for Mistral3Model {
    fn get_mlps(&self) -> Vec<&dyn MlpLayer> {
        self.text_model.normal().get_mlps()
    }
    fn get_mlps_mut(&mut self) -> Vec<&mut Box<dyn MlpLayer>> {
        self.text_model.normal_mut().get_mlps_mut()
    }
    fn create_anymoe_layers(
        &mut self,
        additional_vbs: Vec<ShardedVarBuilder>,
        config: AnyMoeConfig,
        (prefix, mlp): (String, String),
        layers: Vec<usize>,
        expert_type: AnyMoeExpertType,
        gate_vb: Option<ShardedVarBuilder>,
    ) -> Result<()> {
        self.text_model.normal_mut().create_anymoe_layers(
            additional_vbs,
            config,
            (prefix, mlp),
            layers,
            expert_type,
            gate_vb,
        )
    }
    fn amoe_supported(&self) -> bool {
        true
    }
}
