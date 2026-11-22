#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use serde::{Deserialize, Serialize};

use super::text::{ATTENTION_CHUNK_ELEMS, SLIDING_QUERY_CHUNK};
use crate::paged_attention::{
    AttentionBackendKind, CustomAttentionShape, ModelConfigLike, PrefixPrefillAttentionFeatures,
};
use crate::serde_default_fn;

// Raw logits and their softmax, then gathered, joined and contiguous K/V, then chunk outputs and their join.
const WORKSPACE_SCORE_BUFFERS: usize = 2;
const WORKSPACE_KV_BUFFERS: usize = 3;
const WORKSPACE_OUTPUT_BUFFERS: usize = 2;

const LOOPED_LOG_SCALING_N_FLOOR: usize = 8192;
const UNLOOPED_LOG_SCALING_N_FLOOR: usize = 128000;

serde_default_fn!(usize, default_vocab_size, 201024);
serde_default_fn!(usize, default_unpadded_vocab_size, 200058);
serde_default_fn!(usize, default_max_position_embeddings, 1048576);
serde_default_fn!(usize, default_head_dim, 128);
serde_default_fn!(usize, default_num_key_value_heads, 8);
serde_default_fn!(usize, default_d_rel, 16);
serde_default_fn!(usize, default_rel_extent, 1024);
serde_default_fn!(usize, default_sliding_window_size, 1024);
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
    #[serde(default)]
    log_scaling_n_floor: Option<usize>,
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
    // GGUF stores each expert's gate rows before its up rows instead of alternating them.
    #[serde(default, rename = "_mistralrs_expert_gate_up_split")]
    pub expert_gate_up_split: bool,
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

    // The looped checkpoints were trained with a lower floor than the unlooped ones.
    pub fn log_scaling_n_floor(&self) -> usize {
        self.log_scaling_n_floor.unwrap_or(match self.loop_config {
            Some(_) => LOOPED_LOG_SCALING_N_FLOOR,
            None => UNLOOPED_LOG_SCALING_N_FLOOR,
        })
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

// Block drafter shipped next to the checkpoint; target ids index layer visits in execution order.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DrafterConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub local_layer_ids: Vec<usize>,
    pub sliding_window_size: usize,
    pub block_size: usize,
    pub markov_rank: usize,
    pub markov_head_type: String,
    pub target_layer_ids: Vec<usize>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Config {
    pub text_config: TextConfig,
    pub vision_config: Option<VisionConfig>,
    #[serde(default = "default_image_token_id")]
    pub image_token_id: usize,
    #[serde(default = "default_eos_token_id")]
    pub eos_token_id: usize,
    pub mtp_config: Option<DrafterConfig>,
    #[serde(default, rename = "_mistralrs_mtp", skip_serializing)]
    pub mtp: bool,
    #[serde(default, rename = "_mistralrs_mtp_weights", skip_serializing)]
    pub mtp_weights: Option<std::path::PathBuf>,
}

const PREFILL_ATTENTION_PATH: &str =
    "in-place paged relative attention kernel, else fused relative attention (sinks)";
const DECODE_ATTENTION_PATH: &str = "paged relative attention kernel";

// One paged KV cache per cache slot: looped layers keep a separate cache for every pass.
#[derive(Debug, Clone)]
pub struct PagedKvConfig {
    text: TextConfig,
    slot_layers: Vec<usize>,
}

impl PagedKvConfig {
    pub fn new(text: &TextConfig) -> Self {
        let mut slot_layers = vec![0; text.num_visits()];
        for visit in text.visits() {
            slot_layers[visit.cache_slot] = visit.layer;
        }
        Self {
            text: text.clone(),
            slot_layers,
        }
    }
}

impl ModelConfigLike for PagedKvConfig {
    fn max_seq_len(&self) -> usize {
        self.text.max_position_embeddings
    }
    fn num_layers(&self) -> usize {
        self.slot_layers.len()
    }
    fn hidden_size(&self) -> usize {
        self.text.hidden_size
    }
    fn num_kv_heads(&self) -> usize {
        self.text.num_key_value_heads
    }
    fn num_attn_heads(&self) -> usize {
        self.text.num_attention_heads
    }
    fn k_head_dim(&self) -> usize {
        self.text.head_dim
    }
    fn v_head_dim(&self) -> usize {
        self.text.head_dim
    }
    fn num_attn_heads_for_layer(&self, slot: usize) -> usize {
        self.text.num_heads(self.slot_layers[slot])
    }
    fn num_kv_heads_for_layer(&self, slot: usize) -> usize {
        self.text.num_kv_heads(self.slot_layers[slot])
    }
    fn k_head_dim_for_layer(&self, slot: usize) -> usize {
        self.text.layer_head_dim(self.slot_layers[slot])
    }
    fn v_head_dim_for_layer(&self, slot: usize) -> usize {
        self.text.layer_head_dim(self.slot_layers[slot])
    }
    fn sliding_window_for_layer(&self, slot: usize) -> Option<usize> {
        self.text
            .is_sliding(self.slot_layers[slot])
            .then_some(self.text.sliding_window_size)
    }
    fn layer_kv_cache_elements_per_token(&self, slot: usize) -> Option<usize> {
        Some(2 * self.num_kv_heads_for_layer(slot) * self.k_head_dim_for_layer(slot))
    }
    // The model reads the cache itself, so no stock decode kernel has to fit the layout.
    fn attention_backend_kind(&self) -> AttentionBackendKind {
        AttentionBackendKind::Standard
    }
    fn attention_backend_kind_for_layer(&self, _slot: usize) -> AttentionBackendKind {
        AttentionBackendKind::Standard
    }
    fn custom_attention_workspace_bytes(
        &self,
        slot: usize,
        shape: CustomAttentionShape,
    ) -> Option<usize> {
        let CustomAttentionShape {
            batch,
            query_len,
            kv_len,
            dtype_bytes,
        } = shape;
        let layer = self.slot_layers[slot];
        let heads = self.text.num_heads(layer);
        let head_dim = self.text.layer_head_dim(layer);
        let (queries, keys) = match self.sliding_window_for_layer(slot) {
            Some(window) => {
                let queries = query_len.min(SLIDING_QUERY_CHUNK);
                (queries, kv_len.min(window + queries))
            }
            None => (query_len, kv_len),
        };
        let scores = heads
            .saturating_mul(queries)
            .saturating_mul(keys)
            .min(ATTENTION_CHUNK_ELEMS);
        let kv = keys * self.text.num_kv_heads(layer) * 2 * head_dim;
        let output = query_len * heads * head_dim;
        Some(
            batch
                * dtype_bytes
                * (WORKSPACE_SCORE_BUFFERS * scores
                    + WORKSPACE_KV_BUFFERS * kv
                    + WORKSPACE_OUTPUT_BUFFERS * output),
        )
    }

    fn custom_attention_paths(&self, _slot: usize) -> Option<(&'static str, &'static str)> {
        Some((PREFILL_ATTENTION_PATH, DECODE_ATTENTION_PATH))
    }
    fn prefix_prefill_attention_features(
        &self,
        slot: usize,
    ) -> Option<PrefixPrefillAttentionFeatures> {
        Some(PrefixPrefillAttentionFeatures {
            has_sinks: true,
            has_sliding_window: self.text.is_sliding(self.slot_layers[slot]),
            ..Default::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text_json(loop_config: Option<LoopConfig>) -> serde_json::Value {
        serde_json::json!({
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "num_attention_heads": 24,
            "n_routed_experts": 128,
            "intermediate_size": 1152,
            "loop_config": loop_config,
        })
    }

    fn text_config(loop_config: Option<LoopConfig>) -> TextConfig {
        serde_json::from_value(text_json(loop_config)).unwrap()
    }

    #[test]
    fn log_scaling_floor_default_follows_the_loop_config() {
        let floor = |text: serde_json::Value| {
            serde_json::from_value::<TextConfig>(text)
                .unwrap()
                .log_scaling_n_floor()
        };
        let looped = text_json(Some(LoopConfig {
            core_start: 6,
            core_end: 18,
            num_passes: 3,
            gate_rank: 64,
        }));
        assert_eq!(floor(looped), LOOPED_LOG_SCALING_N_FLOOR);
        assert_eq!(floor(text_json(None)), UNLOOPED_LOG_SCALING_N_FLOOR);
        let mut explicit = text_json(None);
        explicit["log_scaling_n_floor"] = 4096.into();
        assert_eq!(floor(explicit), 4096);
    }

    #[test]
    fn paged_cache_has_one_slot_per_visit() {
        let cfg = text_config(Some(LoopConfig {
            core_start: 6,
            core_end: 18,
            num_passes: 3,
            gate_rank: 64,
        }));
        let paged = PagedKvConfig::new(&cfg);
        assert_eq!(paged.num_layers(), 48);
        // slot 24 replays layer 6 (sliding), slot 29 replays layer 11 (full attention)
        assert_eq!(paged.sliding_window_for_layer(24), Some(1024));
        assert_eq!(paged.sliding_window_for_layer(29), None);
        assert_eq!(paged.total_kv_cache_elements_per_token(), 48 * 2 * 8 * 128);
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
