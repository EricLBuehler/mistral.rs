use super::attention_backend::{AttentionBackend, AttentionBackendKind, AttentionLayerSpec};
use crate::flashinfer::FlashInferAttentionBackend;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvCacheLayout {
    Standard,
    StandardNoFlashInfer,
    FlashInferHnd,
    MetalHnd,
    Mla {
        kv_lora_rank: usize,
        kpe_head_dim: usize,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvCacheTopology {
    layer_to_owner: Vec<usize>,
}

impl KvCacheTopology {
    pub fn all_own(num_layers: usize) -> Self {
        Self {
            layer_to_owner: (0..num_layers).collect(),
        }
    }

    pub fn from_layer_owners(layer_to_owner: Vec<usize>) -> Self {
        debug_assert!(layer_to_owner
            .iter()
            .all(|owner| *owner < layer_to_owner.len()));
        Self { layer_to_owner }
    }

    pub fn owner_for_layer(&self, layer_idx: usize) -> usize {
        self.layer_to_owner
            .get(layer_idx)
            .copied()
            .unwrap_or(layer_idx)
    }

    pub fn uses_own_kv_cache_for_layer(&self, layer_idx: usize) -> bool {
        self.owner_for_layer(layer_idx) == layer_idx
    }

    pub fn has_shared_layers(&self) -> bool {
        self.layer_to_owner
            .iter()
            .enumerate()
            .any(|(layer_idx, owner)| layer_idx != *owner)
    }

    pub fn group_ids(&self) -> Vec<u32> {
        if !self.has_shared_layers() {
            return vec![0];
        }

        let mut group_ids = self
            .layer_to_owner
            .iter()
            .map(|owner| u32::try_from(*owner).expect("KV cache owner index exceeds u32"))
            .collect::<Vec<_>>();
        group_ids.sort_unstable();
        group_ids.dedup();
        if group_ids.is_empty() {
            vec![0]
        } else {
            group_ids
        }
    }
}

fn flashinfer_supported_for_model<M: ModelConfigLike + ?Sized>(config: &M) -> bool {
    let backend = FlashInferAttentionBackend;
    (0..config.num_layers())
        .all(|layer_idx| backend.supports_layer(config.attention_layer_spec(layer_idx)))
}

fn select_attention_backend<M: ModelConfigLike + ?Sized>(config: &M) -> AttentionBackendKind {
    let backend = FlashInferAttentionBackend;
    if flashinfer_supported_for_model(config) {
        backend.kind()
    } else {
        AttentionBackendKind::Standard
    }
}

fn select_attention_backend_for_layer<M: ModelConfigLike + ?Sized>(
    config: &M,
    layer_idx: usize,
) -> AttentionBackendKind {
    let backend = FlashInferAttentionBackend;
    if backend.supports_layer(config.attention_layer_spec(layer_idx)) {
        backend.kind()
    } else {
        AttentionBackendKind::Standard
    }
}

fn select_kv_cache_layout<M: ModelConfigLike + ?Sized>(
    requested_layout: KvCacheLayout,
    config: &M,
) -> KvCacheLayout {
    match requested_layout {
        KvCacheLayout::Mla { .. } | KvCacheLayout::MetalHnd => requested_layout,
        KvCacheLayout::StandardNoFlashInfer => KvCacheLayout::Standard,
        KvCacheLayout::FlashInferHnd | KvCacheLayout::Standard => {
            match config.attention_backend_kind() {
                AttentionBackendKind::FlashInfer => KvCacheLayout::FlashInferHnd,
                AttentionBackendKind::Standard => KvCacheLayout::Standard,
            }
        }
    }
}

fn select_kv_cache_layout_for_layer<M: ModelConfigLike + ?Sized>(
    requested_layout: KvCacheLayout,
    config: &M,
    layer_idx: usize,
) -> KvCacheLayout {
    match requested_layout {
        KvCacheLayout::Mla { .. } | KvCacheLayout::MetalHnd => requested_layout,
        KvCacheLayout::StandardNoFlashInfer => KvCacheLayout::Standard,
        KvCacheLayout::FlashInferHnd | KvCacheLayout::Standard => {
            match config.attention_backend_kind_for_layer(layer_idx) {
                AttentionBackendKind::FlashInfer => KvCacheLayout::FlashInferHnd,
                AttentionBackendKind::Standard => KvCacheLayout::Standard,
            }
        }
    }
}

pub trait ModelConfigLike {
    fn max_seq_len(&self) -> usize;
    fn num_layers(&self) -> usize;
    fn hidden_size(&self) -> usize;
    fn num_kv_heads(&self) -> usize;
    fn num_attn_heads(&self) -> usize;
    fn k_head_dim(&self) -> usize;
    fn v_head_dim(&self) -> usize;
    fn num_attn_heads_for_layer(&self, _layer_idx: usize) -> usize {
        self.num_attn_heads()
    }
    fn num_kv_heads_for_layer(&self, _layer_idx: usize) -> usize {
        self.num_kv_heads()
    }
    fn k_head_dim_for_layer(&self, _layer_idx: usize) -> usize {
        self.k_head_dim()
    }
    fn v_head_dim_for_layer(&self, _layer_idx: usize) -> usize {
        self.v_head_dim()
    }
    fn sliding_window_for_layer(&self, _layer_idx: usize) -> Option<usize> {
        None
    }
    fn has_kv_cache_sharing(&self) -> bool {
        false
    }
    fn kv_cache_topology(&self) -> KvCacheTopology {
        KvCacheTopology::all_own(self.num_layers())
    }
    fn uses_own_kv_cache_for_layer(&self, layer_idx: usize) -> bool {
        !self.has_kv_cache_sharing()
            || self
                .kv_cache_topology()
                .uses_own_kv_cache_for_layer(layer_idx)
    }
    /// False for layers with no paged KV cache at all, e.g. the linear/recurrent half of a hybrid model.
    fn layer_has_paged_kv_cache(&self, _layer_idx: usize) -> bool {
        true
    }
    /// Paged KV elements per token for one layer, or `None` when the layer keeps no paged cache.
    fn layer_kv_cache_elements_per_token(&self, layer_idx: usize) -> Option<usize> {
        self.layer_has_paged_kv_cache(layer_idx)
            .then(|| self.kv_cache_elements_per_token())
    }
    /// Summed over every layer holding a paged cache. Size against this rather than multiplying a
    /// per-layer average by a layer count: the two diverge as soon as layers differ from each other.
    fn total_kv_cache_elements_per_token(&self) -> usize {
        (0..self.num_layers())
            .filter_map(|idx| self.layer_kv_cache_elements_per_token(idx))
            .sum()
    }
    fn kv_cache_group_ids(&self) -> Vec<u32> {
        if self.has_kv_cache_sharing() {
            self.kv_cache_topology().group_ids()
        } else {
            vec![0]
        }
    }
    fn attention_layer_spec(&self, layer_idx: usize) -> AttentionLayerSpec {
        AttentionLayerSpec {
            q_heads: self.num_attn_heads_for_layer(layer_idx),
            kv_heads: self.num_kv_heads_for_layer(layer_idx),
            k_head_dim: self.k_head_dim_for_layer(layer_idx),
            v_head_dim: self.v_head_dim_for_layer(layer_idx),
        }
    }
    fn attention_backend_kind(&self) -> AttentionBackendKind {
        select_attention_backend(self)
    }
    fn attention_backend_kind_for_layer(&self, layer_idx: usize) -> AttentionBackendKind {
        select_attention_backend_for_layer(self, layer_idx)
    }
    fn kv_cache_layout(&self) -> KvCacheLayout {
        select_kv_cache_layout(KvCacheLayout::Standard, self)
    }
    fn kv_cache_layout_for_layer(&self, layer_idx: usize) -> KvCacheLayout {
        select_kv_cache_layout_for_layer(KvCacheLayout::Standard, self, layer_idx)
    }
    fn kv_cache_elements_per_token(&self) -> usize {
        self.num_kv_heads() * (self.k_head_dim() + self.v_head_dim())
    }

    fn prefix_prefill_attention_features(
        &self,
        _layer_idx: usize,
    ) -> Option<PrefixPrefillAttentionFeatures> {
        None
    }
    /// `(prefill, decode)` names for a layer that reads the paged cache with its own kernels.
    fn custom_attention_paths(&self, _layer_idx: usize) -> Option<(&'static str, &'static str)> {
        None
    }
    /// Peak prefill attention bytes for a layer that reads the paged cache with its own kernels.
    fn custom_attention_workspace_bytes(
        &self,
        _layer_idx: usize,
        _shape: CustomAttentionShape,
    ) -> Option<usize> {
        None
    }
    /// Most keys any prompt query attends through the dense prefix path; longer contexts take a
    /// sparse path that needs no prefix workspace.
    fn prefix_prefill_kv_len_cap(&self) -> Option<usize> {
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CustomAttentionShape {
    pub batch: usize,
    pub query_len: usize,
    pub kv_len: usize,
    pub dtype_bytes: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefixPrefillAttentionFeatures {
    pub has_alibi: bool,
    pub has_sinks: bool,
    pub has_softcap: bool,
    pub has_sliding_window: bool,
}

pub(crate) fn with_attention_features(
    base: std::sync::Arc<dyn ModelConfigLike + Send + Sync>,
    fallback: Option<PrefixPrefillAttentionFeatures>,
) -> std::sync::Arc<dyn ModelConfigLike + Send + Sync> {
    match fallback {
        Some(fallback) => std::sync::Arc::new(AttentionFeaturesConfig::new(base, Some(fallback))),
        None => base,
    }
}

pub(crate) struct AttentionFeaturesConfig<M> {
    base: M,
    fallback: Option<PrefixPrefillAttentionFeatures>,
}

impl<M> AttentionFeaturesConfig<M> {
    pub(crate) fn new(base: M, fallback: Option<PrefixPrefillAttentionFeatures>) -> Self {
        Self { base, fallback }
    }
}

impl<M: std::ops::Deref> ModelConfigLike for AttentionFeaturesConfig<M>
where
    M::Target: ModelConfigLike,
{
    fn max_seq_len(&self) -> usize {
        self.base.max_seq_len()
    }

    fn num_layers(&self) -> usize {
        self.base.num_layers()
    }

    fn hidden_size(&self) -> usize {
        self.base.hidden_size()
    }

    fn num_kv_heads(&self) -> usize {
        self.base.num_kv_heads()
    }

    fn num_attn_heads(&self) -> usize {
        self.base.num_attn_heads()
    }

    fn k_head_dim(&self) -> usize {
        self.base.k_head_dim()
    }

    fn v_head_dim(&self) -> usize {
        self.base.v_head_dim()
    }

    fn has_kv_cache_sharing(&self) -> bool {
        self.base.has_kv_cache_sharing()
    }

    fn kv_cache_topology(&self) -> KvCacheTopology {
        self.base.kv_cache_topology()
    }

    fn total_kv_cache_elements_per_token(&self) -> usize {
        self.base.total_kv_cache_elements_per_token()
    }

    fn kv_cache_group_ids(&self) -> Vec<u32> {
        self.base.kv_cache_group_ids()
    }

    fn attention_backend_kind(&self) -> AttentionBackendKind {
        self.base.attention_backend_kind()
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.base.kv_cache_layout()
    }

    fn kv_cache_elements_per_token(&self) -> usize {
        self.base.kv_cache_elements_per_token()
    }

    fn num_attn_heads_for_layer(&self, layer_idx: usize) -> usize {
        self.base.num_attn_heads_for_layer(layer_idx)
    }

    fn num_kv_heads_for_layer(&self, layer_idx: usize) -> usize {
        self.base.num_kv_heads_for_layer(layer_idx)
    }

    fn k_head_dim_for_layer(&self, layer_idx: usize) -> usize {
        self.base.k_head_dim_for_layer(layer_idx)
    }

    fn v_head_dim_for_layer(&self, layer_idx: usize) -> usize {
        self.base.v_head_dim_for_layer(layer_idx)
    }

    fn sliding_window_for_layer(&self, layer_idx: usize) -> Option<usize> {
        self.base.sliding_window_for_layer(layer_idx)
    }

    fn uses_own_kv_cache_for_layer(&self, layer_idx: usize) -> bool {
        self.base.uses_own_kv_cache_for_layer(layer_idx)
    }

    fn layer_has_paged_kv_cache(&self, layer_idx: usize) -> bool {
        self.base.layer_has_paged_kv_cache(layer_idx)
    }

    fn layer_kv_cache_elements_per_token(&self, layer_idx: usize) -> Option<usize> {
        self.base.layer_kv_cache_elements_per_token(layer_idx)
    }

    fn attention_layer_spec(&self, layer_idx: usize) -> AttentionLayerSpec {
        self.base.attention_layer_spec(layer_idx)
    }

    fn attention_backend_kind_for_layer(&self, layer_idx: usize) -> AttentionBackendKind {
        self.base.attention_backend_kind_for_layer(layer_idx)
    }

    fn kv_cache_layout_for_layer(&self, layer_idx: usize) -> KvCacheLayout {
        self.base.kv_cache_layout_for_layer(layer_idx)
    }

    fn prefix_prefill_attention_features(
        &self,
        layer_idx: usize,
    ) -> Option<PrefixPrefillAttentionFeatures> {
        if !self.layer_has_paged_kv_cache(layer_idx) {
            return None;
        }
        self.base
            .prefix_prefill_attention_features(layer_idx)
            .or(self.fallback)
    }

    fn prefix_prefill_kv_len_cap(&self) -> Option<usize> {
        self.base.prefix_prefill_kv_len_cap()
    }
    fn custom_attention_paths(&self, layer_idx: usize) -> Option<(&'static str, &'static str)> {
        self.base.custom_attention_paths(layer_idx)
    }
    fn custom_attention_workspace_bytes(
        &self,
        layer_idx: usize,
        shape: CustomAttentionShape,
    ) -> Option<usize> {
        self.base.custom_attention_workspace_bytes(layer_idx, shape)
    }
}

#[derive(Clone)]
pub struct ModelConfigMetadata {
    pub max_seq_len: usize,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub num_kv_heads: usize,
    pub num_attn_heads: usize,
    pub sliding_window: Option<usize>,
    pub k_head_dim: usize,
    pub v_head_dim: usize,
    pub kv_cache_layout: KvCacheLayout,
}

impl ModelConfigLike for ModelConfigMetadata {
    fn sliding_window_for_layer(&self, _layer_idx: usize) -> Option<usize> {
        self.sliding_window
    }
    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }
    fn hidden_size(&self) -> usize {
        self.hidden_size
    }
    fn num_attn_heads(&self) -> usize {
        self.num_attn_heads
    }
    fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }
    fn num_layers(&self) -> usize {
        self.num_layers
    }
    fn k_head_dim(&self) -> usize {
        self.k_head_dim
    }
    fn v_head_dim(&self) -> usize {
        self.v_head_dim
    }
    fn attention_backend_kind(&self) -> AttentionBackendKind {
        match self.kv_cache_layout {
            KvCacheLayout::Mla { .. }
            | KvCacheLayout::StandardNoFlashInfer
            | KvCacheLayout::MetalHnd => AttentionBackendKind::Standard,
            KvCacheLayout::FlashInferHnd | KvCacheLayout::Standard => {
                select_attention_backend(self)
            }
        }
    }
    fn attention_backend_kind_for_layer(&self, layer_idx: usize) -> AttentionBackendKind {
        match self.kv_cache_layout {
            KvCacheLayout::Mla { .. }
            | KvCacheLayout::StandardNoFlashInfer
            | KvCacheLayout::MetalHnd => AttentionBackendKind::Standard,
            KvCacheLayout::FlashInferHnd | KvCacheLayout::Standard => {
                select_attention_backend_for_layer(self, layer_idx)
            }
        }
    }
    fn kv_cache_layout(&self) -> KvCacheLayout {
        select_kv_cache_layout(self.kv_cache_layout, self)
    }
    fn kv_cache_layout_for_layer(&self, layer_idx: usize) -> KvCacheLayout {
        select_kv_cache_layout_for_layer(self.kv_cache_layout, self, layer_idx)
    }
    fn kv_cache_elements_per_token(&self) -> usize {
        match self.kv_cache_layout() {
            KvCacheLayout::Standard
            | KvCacheLayout::StandardNoFlashInfer
            | KvCacheLayout::MetalHnd
            | KvCacheLayout::FlashInferHnd => {
                self.num_kv_heads * (self.k_head_dim + self.v_head_dim)
            }
            KvCacheLayout::Mla {
                kv_lora_rank,
                kpe_head_dim,
            } => kv_lora_rank + kpe_head_dim,
        }
    }
}

/// Base config plus a per-layer mask of which layers keep a paged KV cache.
///
/// Hybrid models interleave attention layers with linear/recurrent ones that hold no paged cache.
/// Sizing the cache off `num_layers` there over-allocates by the ratio of attention to total layers.
#[derive(Clone)]
pub struct HybridPagedKvCacheConfig {
    base: ModelConfigMetadata,
    paged_layers: Vec<bool>,
    prefix_prefill_attention_features: Vec<Option<PrefixPrefillAttentionFeatures>>,
}

impl HybridPagedKvCacheConfig {
    pub fn new(base: ModelConfigMetadata, paged_layers: Vec<bool>) -> Self {
        let num_layers = base.num_layers();
        Self {
            base,
            paged_layers,
            prefix_prefill_attention_features: vec![None; num_layers],
        }
    }

    pub fn with_prefix_prefill_attention_features(
        mut self,
        features: Vec<PrefixPrefillAttentionFeatures>,
    ) -> Self {
        assert_eq!(features.len(), self.paged_layers.len());
        self.prefix_prefill_attention_features = features.into_iter().map(Some).collect();
        self
    }

    pub fn with_uniform_prefix_prefill_attention_features(
        mut self,
        features: PrefixPrefillAttentionFeatures,
    ) -> Self {
        for (features_slot, has_paged_cache) in self
            .prefix_prefill_attention_features
            .iter_mut()
            .zip(&self.paged_layers)
        {
            if *has_paged_cache {
                *features_slot = Some(features);
            }
        }
        self
    }
}

impl ModelConfigLike for HybridPagedKvCacheConfig {
    fn sliding_window_for_layer(&self, layer_idx: usize) -> Option<usize> {
        self.base.sliding_window_for_layer(layer_idx)
    }
    fn max_seq_len(&self) -> usize {
        self.base.max_seq_len()
    }
    fn num_layers(&self) -> usize {
        self.base.num_layers()
    }
    fn hidden_size(&self) -> usize {
        self.base.hidden_size()
    }
    fn num_kv_heads(&self) -> usize {
        self.base.num_kv_heads()
    }
    fn num_attn_heads(&self) -> usize {
        self.base.num_attn_heads()
    }
    fn k_head_dim(&self) -> usize {
        self.base.k_head_dim()
    }
    fn v_head_dim(&self) -> usize {
        self.base.v_head_dim()
    }
    fn num_attn_heads_for_layer(&self, layer_idx: usize) -> usize {
        self.base.num_attn_heads_for_layer(layer_idx)
    }
    fn num_kv_heads_for_layer(&self, layer_idx: usize) -> usize {
        self.base.num_kv_heads_for_layer(layer_idx)
    }
    fn k_head_dim_for_layer(&self, layer_idx: usize) -> usize {
        self.base.k_head_dim_for_layer(layer_idx)
    }
    fn v_head_dim_for_layer(&self, layer_idx: usize) -> usize {
        self.base.v_head_dim_for_layer(layer_idx)
    }
    fn has_kv_cache_sharing(&self) -> bool {
        self.base.has_kv_cache_sharing()
    }
    fn kv_cache_topology(&self) -> KvCacheTopology {
        self.base.kv_cache_topology()
    }
    fn attention_backend_kind(&self) -> AttentionBackendKind {
        self.base.attention_backend_kind()
    }
    fn attention_backend_kind_for_layer(&self, layer_idx: usize) -> AttentionBackendKind {
        self.base.attention_backend_kind_for_layer(layer_idx)
    }
    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.base.kv_cache_layout()
    }
    fn kv_cache_layout_for_layer(&self, layer_idx: usize) -> KvCacheLayout {
        self.base.kv_cache_layout_for_layer(layer_idx)
    }
    fn kv_cache_elements_per_token(&self) -> usize {
        self.base.kv_cache_elements_per_token()
    }
    fn layer_has_paged_kv_cache(&self, layer_idx: usize) -> bool {
        self.paged_layers.get(layer_idx).copied().unwrap_or(true)
    }
    fn prefix_prefill_attention_features(
        &self,
        layer_idx: usize,
    ) -> Option<PrefixPrefillAttentionFeatures> {
        if !self.layer_has_paged_kv_cache(layer_idx) {
            return None;
        }
        self.prefix_prefill_attention_features
            .get(layer_idx)
            .copied()
            .flatten()
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AttentionBackendKind, KvCacheLayout, KvCacheTopology, ModelConfigLike, ModelConfigMetadata,
    };

    #[test]
    fn attention_feature_fallback_preserves_geometry_and_per_layer_features() {
        use super::{
            with_attention_features, HybridPagedKvCacheConfig, PrefixPrefillAttentionFeatures,
        };
        use std::sync::Arc;

        let known = PrefixPrefillAttentionFeatures {
            has_sliding_window: true,
            ..Default::default()
        };
        let fallback = PrefixPrefillAttentionFeatures {
            has_softcap: true,
            ..Default::default()
        };
        let base = Arc::new(HybridPagedKvCacheConfig {
            base: ModelConfigMetadata {
                max_seq_len: 8192,
                num_layers: 3,
                hidden_size: 512,
                num_kv_heads: 2,
                num_attn_heads: 8,
                sliding_window: Some(256),
                k_head_dim: 64,
                v_head_dim: 96,
                kv_cache_layout: KvCacheLayout::StandardNoFlashInfer,
            },
            paged_layers: vec![true, true, false],
            prefix_prefill_attention_features: vec![Some(known), None, None],
        });
        let wrapped = with_attention_features(base.clone(), Some(fallback));
        assert_eq!(wrapped.prefix_prefill_attention_features(0), Some(known));
        assert_eq!(wrapped.prefix_prefill_attention_features(1), Some(fallback));
        assert_eq!(wrapped.prefix_prefill_attention_features(2), None);
        assert_eq!(wrapped.max_seq_len(), base.max_seq_len());
        assert_eq!(wrapped.num_layers(), base.num_layers());
        assert_eq!(wrapped.hidden_size(), base.hidden_size());
        assert_eq!(wrapped.kv_cache_layout(), base.kv_cache_layout());
        assert_eq!(
            wrapped.total_kv_cache_elements_per_token(),
            base.total_kv_cache_elements_per_token()
        );
        for layer in 0..base.num_layers() {
            assert_eq!(
                wrapped.num_attn_heads_for_layer(layer),
                base.num_attn_heads_for_layer(layer)
            );
            assert_eq!(
                wrapped.num_kv_heads_for_layer(layer),
                base.num_kv_heads_for_layer(layer)
            );
            assert_eq!(
                wrapped.k_head_dim_for_layer(layer),
                base.k_head_dim_for_layer(layer)
            );
            assert_eq!(
                wrapped.v_head_dim_for_layer(layer),
                base.v_head_dim_for_layer(layer)
            );
            assert_eq!(
                wrapped.sliding_window_for_layer(layer),
                base.sliding_window_for_layer(layer)
            );
            assert_eq!(
                wrapped.layer_kv_cache_elements_per_token(layer),
                base.layer_kv_cache_elements_per_token(layer)
            );
            assert_eq!(
                wrapped.attention_backend_kind_for_layer(layer),
                base.attention_backend_kind_for_layer(layer)
            );
        }
        let original: Arc<dyn ModelConfigLike + Send + Sync> = base;
        assert!(Arc::ptr_eq(
            &original,
            &with_attention_features(original.clone(), None)
        ));
    }

    #[test]
    fn attention_feature_fallback_preserves_dense_prefix_cap() {
        struct CappedConfig;
        impl ModelConfigLike for CappedConfig {
            fn max_seq_len(&self) -> usize {
                65_536
            }
            fn num_layers(&self) -> usize {
                1
            }
            fn hidden_size(&self) -> usize {
                512
            }
            fn num_kv_heads(&self) -> usize {
                2
            }
            fn num_attn_heads(&self) -> usize {
                8
            }
            fn k_head_dim(&self) -> usize {
                64
            }
            fn v_head_dim(&self) -> usize {
                64
            }
            fn prefix_prefill_kv_len_cap(&self) -> Option<usize> {
                Some(1024)
            }
        }

        let base = std::sync::Arc::new(CappedConfig);
        for fallback in [None, Some(super::PrefixPrefillAttentionFeatures::default())] {
            let wrapped = super::with_attention_features(base.clone(), fallback);
            assert_eq!(wrapped.prefix_prefill_kv_len_cap(), Some(1024));
            let borrowed = super::AttentionFeaturesConfig::new(wrapped.as_ref(), fallback);
            assert_eq!(borrowed.prefix_prefill_kv_len_cap(), Some(1024));
        }
    }

    #[test]
    fn all_own_topology_uses_single_prefix_cache_group() {
        let topology = KvCacheTopology::all_own(4);
        assert_eq!(topology.group_ids(), vec![0]);
        assert!(!topology.has_shared_layers());
        assert!(topology.uses_own_kv_cache_for_layer(3));
    }

    #[test]
    fn shared_topology_groups_by_owner_layers() {
        let topology = KvCacheTopology::from_layer_owners(vec![0, 1, 0, 1, 4]);
        assert_eq!(topology.group_ids(), vec![0, 1, 4]);
        assert!(topology.has_shared_layers());
        assert!(topology.uses_own_kv_cache_for_layer(1));
        assert!(!topology.uses_own_kv_cache_for_layer(2));
        assert_eq!(topology.owner_for_layer(3), 1);
    }

    #[test]
    fn hybrid_totals_skip_layers_without_a_paged_cache() {
        let base = ModelConfigMetadata {
            max_seq_len: 32_768,
            num_layers: 4,
            hidden_size: 896,
            num_kv_heads: 2,
            num_attn_heads: 16,
            sliding_window: None,
            k_head_dim: 128,
            v_head_dim: 128,
            kv_cache_layout: KvCacheLayout::Standard,
        };
        let per_layer = base.kv_cache_elements_per_token();
        assert_eq!(base.total_kv_cache_elements_per_token(), 4 * per_layer);

        let hybrid = super::HybridPagedKvCacheConfig::new(base, vec![true, false, false, true]);
        assert_eq!(hybrid.total_kv_cache_elements_per_token(), 2 * per_layer);
        assert_eq!(hybrid.layer_kv_cache_elements_per_token(1), None);
    }

    #[test]
    fn asymmetric_head_dimensions_charge_actual_key_and_value_storage() {
        let mut config = ModelConfigMetadata {
            max_seq_len: 4096,
            num_layers: 3,
            hidden_size: 512,
            num_kv_heads: 2,
            num_attn_heads: 8,
            sliding_window: None,
            k_head_dim: 64,
            v_head_dim: 128,
            kv_cache_layout: KvCacheLayout::StandardNoFlashInfer,
        };
        assert_eq!(config.kv_cache_elements_per_token(), 2 * (64 + 128));
        assert_eq!(
            config.total_kv_cache_elements_per_token(),
            3 * 2 * (64 + 128)
        );
        config.kv_cache_layout = KvCacheLayout::Mla {
            kv_lora_rank: 512,
            kpe_head_dim: 64,
        };
        assert_eq!(config.kv_cache_elements_per_token(), 512 + 64);
        assert_eq!(config.total_kv_cache_elements_per_token(), 3 * (512 + 64));
    }

    #[test]
    fn unsupported_flashinfer_group_uses_standard_paged_attention() {
        let config = ModelConfigMetadata {
            max_seq_len: 32_768,
            num_layers: 24,
            hidden_size: 1152,
            num_kv_heads: 2,
            num_attn_heads: 18,
            sliding_window: None,
            k_head_dim: 64,
            v_head_dim: 64,
            kv_cache_layout: KvCacheLayout::Standard,
        };

        assert_eq!(
            config.attention_backend_kind(),
            AttentionBackendKind::Standard
        );
        assert_eq!(config.kv_cache_layout(), KvCacheLayout::Standard);
    }
}
