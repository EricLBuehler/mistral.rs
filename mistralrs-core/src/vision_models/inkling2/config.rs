#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use serde::{Deserialize, Serialize};

use crate::serde_default_fn;

serde_default_fn!(usize, default_vocab_size, 201024);
serde_default_fn!(usize, default_unpadded_vocab_size, 200058);
serde_default_fn!(usize, default_max_position_embeddings, 1048576);
serde_default_fn!(usize, default_head_dim, 128);
serde_default_fn!(usize, default_num_key_value_heads, 8);
serde_default_fn!(usize, default_d_rel, 16);
serde_default_fn!(usize, default_rel_extent, 1024);
serde_default_fn!(usize, default_sliding_window_size, 1024);
serde_default_fn!(usize, default_log_scaling_n_floor, 8192);
serde_default_fn!(f64, default_log_scaling_alpha, 0.1);
serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f64, default_qk_l2_clip_threshold, 22.627416997969522);
serde_default_fn!(f64, default_rel_l2_clip_threshold, 8.0);
serde_default_fn!(usize, default_sconv_kernel_size, 4);
serde_default_fn!(f64, default_final_logit_softcapping, 30.0);
serde_default_fn!(usize, default_n_layers_per_attn_res_block, 6);
serde_default_fn!(usize, default_num_experts_per_tok, 8);
serde_default_fn!(f64, default_mlp_gate_softcap, 4.0);
serde_default_fn!(f64, default_mlp_up_softcap, 25.0);
serde_default_fn!(f64, default_route_scale, 8.0);
serde_default_fn!(usize, default_eos_token_id, 200006);
serde_default_fn!(usize, default_image_token_id, 200054);
serde_default_fn!(usize, default_num_passes, 1);
serde_default_fn!(usize, default_temporal_patch_size, 2);
serde_default_fn!(usize, default_native_patch_size, 20);
serde_default_fn!(usize, default_adapter_merge_size, 2);
serde_default_fn!(usize, default_projection_hidden_dim, 4096);
serde_default_fn!(usize, default_vision_hidden_size, 1024);
serde_default_fn!(usize, default_vision_num_hidden_layers, 23);
serde_default_fn!(usize, default_vision_num_attention_heads, 16);
serde_default_fn!(f64, default_mlp_ratio, 4.0);
serde_default_fn!(usize, default_posemb_grid_size, 32);
serde_default_fn!(f64, default_layer_norm_eps, 1e-5);
serde_default_fn!(f64, default_vision_rope_theta, 10000.0);
serde_default_fn!(usize, default_num_channels, 3);

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LoopConfig {
    pub core_start: usize,
    pub core_end: usize,
    #[serde(default = "default_num_passes")]
    pub num_passes: usize,
    pub gate_rank: usize,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TextConfig {
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    #[serde(default = "default_unpadded_vocab_size")]
    pub unpadded_vocab_size: usize,
    #[serde(
        default = "default_max_position_embeddings",
        alias = "model_max_length"
    )]
    pub max_position_embeddings: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default = "default_num_key_value_heads")]
    pub num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    pub swa_num_attention_heads: Option<usize>,
    pub swa_num_key_value_heads: Option<usize>,
    pub swa_head_dim: Option<usize>,
    #[serde(default = "default_sliding_window_size", alias = "sliding_window")]
    pub sliding_window_size: usize,
    #[serde(default = "default_d_rel")]
    pub d_rel: usize,
    #[serde(default = "default_rel_extent")]
    pub rel_extent: usize,
    #[serde(default = "default_log_scaling_n_floor")]
    pub log_scaling_n_floor: usize,
    #[serde(default = "default_log_scaling_alpha")]
    pub log_scaling_alpha: f64,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_qk_l2_clip_threshold")]
    pub qk_l2_clip_threshold: f64,
    #[serde(default = "default_rel_l2_clip_threshold")]
    pub rel_l2_clip_threshold: f64,
    pub local_layer_ids: Option<Vec<usize>>,
    pub layer_types: Option<Vec<String>>,
    #[serde(default = "default_sconv_kernel_size", alias = "conv_kernel_size")]
    pub sconv_kernel_size: usize,
    #[serde(default = "default_final_logit_softcapping")]
    pub final_logit_softcapping: f64,
    #[serde(default = "default_n_layers_per_attn_res_block")]
    pub n_layers_per_attn_res_block: usize,
    #[serde(alias = "num_local_experts")]
    pub n_routed_experts: usize,
    #[serde(default = "default_num_experts_per_tok")]
    pub num_experts_per_tok: usize,
    #[serde(alias = "moe_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_mlp_gate_softcap")]
    pub mlp_gate_softcap: f64,
    #[serde(default = "default_mlp_up_softcap")]
    pub mlp_up_softcap: f64,
    #[serde(default = "default_route_scale", alias = "routed_scaling_factor")]
    pub route_scale: f64,
    pub loop_config: Option<LoopConfig>,
}

// One entry per layer application, in execution order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerVisit {
    pub layer: usize,
    pub pass: usize,
    pub cache_slot: usize,
}

impl TextConfig {
    pub fn is_sliding(&self, layer_idx: usize) -> bool {
        if let Some(layer_types) = &self.layer_types {
            return layer_types[layer_idx] == "hybrid_sliding";
        }
        match &self.local_layer_ids {
            Some(ids) => ids.contains(&layer_idx),
            None => !(layer_idx + 1).is_multiple_of(self.n_layers_per_attn_res_block),
        }
    }

    pub fn num_heads(&self, layer_idx: usize) -> usize {
        if self.is_sliding(layer_idx) {
            self.swa_num_attention_heads
                .unwrap_or(self.num_attention_heads)
        } else {
            self.num_attention_heads
        }
    }

    pub fn num_kv_heads(&self, layer_idx: usize) -> usize {
        if self.is_sliding(layer_idx) {
            self.swa_num_key_value_heads
                .unwrap_or(self.num_key_value_heads)
        } else {
            self.num_key_value_heads
        }
    }

    pub fn layer_head_dim(&self, layer_idx: usize) -> usize {
        if self.is_sliding(layer_idx) {
            self.swa_head_dim.unwrap_or(self.head_dim)
        } else {
            self.head_dim
        }
    }

    pub fn loop_range(&self) -> std::ops::Range<usize> {
        match &self.loop_config {
            Some(cfg) => cfg.core_start..cfg.core_end,
            None => 0..0,
        }
    }

    pub fn num_passes(&self) -> usize {
        self.loop_config.as_ref().map_or(1, |cfg| cfg.num_passes)
    }

    pub fn is_loop_layer(&self, layer_idx: usize) -> bool {
        self.loop_range().contains(&layer_idx)
    }

    // Cache slots follow HF: the base layers first, then one extra block per later pass.
    pub fn visits(&self) -> Vec<LayerVisit> {
        let core = self.loop_range();
        let mut visits = Vec::with_capacity(self.num_visits());
        for layer in 0..core.start.min(self.num_hidden_layers) {
            visits.push(LayerVisit {
                layer,
                pass: 0,
                cache_slot: layer,
            });
        }
        for pass in 0..self.num_passes() {
            for layer in core.clone() {
                let cache_slot = if pass == 0 {
                    layer
                } else {
                    self.num_hidden_layers + (pass - 1) * core.len() + layer - core.start
                };
                visits.push(LayerVisit {
                    layer,
                    pass,
                    cache_slot,
                });
            }
        }
        for layer in core.end..self.num_hidden_layers {
            visits.push(LayerVisit {
                layer,
                pass: 0,
                cache_slot: layer,
            });
        }
        visits
    }

    pub fn num_visits(&self) -> usize {
        self.num_hidden_layers + (self.num_passes() - 1) * self.loop_range().len()
    }

    pub fn validate(&self) -> candle_core::Result<()> {
        let block = self.n_layers_per_attn_res_block;
        if let Some(cfg) = &self.loop_config {
            if cfg.num_passes == 0
                || cfg.core_start == 0
                || cfg.core_start >= cfg.core_end
                || cfg.core_end > self.num_hidden_layers
                || !cfg.core_start.is_multiple_of(block)
                || !cfg.core_end.is_multiple_of(block)
            {
                candle_core::bail!("Inkling2 loop_config {cfg:?} is not block aligned");
            }
        }
        if !self.hidden_size.is_multiple_of(self.num_key_value_heads) {
            candle_core::bail!("Inkling2 hidden size must divide into key/value heads");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct VisionConfig {
    #[serde(default = "default_vision_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_vision_num_hidden_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_vision_num_attention_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_num_channels")]
    pub num_channels: usize,
    #[serde(default = "default_native_patch_size", alias = "patch_size")]
    pub native_patch_size: usize,
    #[serde(default = "default_temporal_patch_size")]
    pub temporal_patch_size: usize,
    #[serde(default = "default_adapter_merge_size", alias = "spatial_merge_size")]
    pub adapter_merge_size: usize,
    #[serde(default = "default_projection_hidden_dim")]
    pub projection_hidden_dim: usize,
    #[serde(default)]
    pub projector_bias: bool,
    #[serde(default = "default_mlp_ratio")]
    pub mlp_ratio: f64,
    pub intermediate_size: Option<usize>,
    #[serde(default = "default_posemb_grid_size")]
    pub posemb_grid_size: usize,
    #[serde(default = "default_layer_norm_eps")]
    pub layer_norm_eps: f64,
    #[serde(default = "default_vision_rope_theta")]
    pub rope_theta: f64,
}

impl VisionConfig {
    pub fn intermediate_size(&self) -> usize {
        self.intermediate_size
            .unwrap_or((self.hidden_size as f64 * self.mlp_ratio) as usize)
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn token_patch_size(&self) -> usize {
        self.native_patch_size * self.adapter_merge_size
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Config {
    pub text_config: TextConfig,
    pub vision_config: VisionConfig,
    #[serde(default = "default_image_token_id")]
    pub image_token_id: usize,
    #[serde(default = "default_eos_token_id")]
    pub eos_token_id: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text_config(loop_config: Option<LoopConfig>) -> TextConfig {
        serde_json::from_value(serde_json::json!({
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "num_attention_heads": 24,
            "n_routed_experts": 128,
            "intermediate_size": 1152,
            "loop_config": loop_config,
        }))
        .unwrap()
    }

    #[test]
    fn looped_visits_get_their_own_cache_slots() {
        let cfg = text_config(Some(LoopConfig {
            core_start: 6,
            core_end: 18,
            num_passes: 3,
            gate_rank: 64,
        }));
        let visits = cfg.visits();
        assert_eq!(visits.len(), 48);
        assert_eq!(cfg.num_visits(), 48);
        assert_eq!(
            visits[18],
            LayerVisit {
                layer: 6,
                pass: 1,
                cache_slot: 24
            }
        );
        assert_eq!(
            visits[41],
            LayerVisit {
                layer: 17,
                pass: 2,
                cache_slot: 47
            }
        );
        assert_eq!(
            visits[42],
            LayerVisit {
                layer: 18,
                pass: 0,
                cache_slot: 18
            }
        );
        let mut slots = visits.iter().map(|v| v.cache_slot).collect::<Vec<_>>();
        slots.sort_unstable();
        assert_eq!(slots, (0..48).collect::<Vec<_>>());
    }

    #[test]
    fn unlooped_config_visits_each_layer_once() {
        let cfg = text_config(None);
        assert_eq!(cfg.num_visits(), 24);
        assert!(cfg.visits().iter().all(|v| v.pass == 0));
        assert!(cfg.is_sliding(4) && !cfg.is_sliding(5));
    }
}
