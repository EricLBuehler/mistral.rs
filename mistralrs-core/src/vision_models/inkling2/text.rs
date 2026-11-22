#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use candle_core::{DType, Device, Result, Tensor, D};
use candle_nn::Linear;
use mistralrs_quant::{
    routed_moe::RoutedPackedExperts, GateUpLayout, LoraExpertExecution, LoraExpertProjectionNames,
    LoraExpertSiteHandle, LoraExpertSiteSpec, LoraGateUpOrder, LoraSiteKey, Nvfp4ActivationMode,
    Nvfp4LayerParts, QuantMethod, QuantMethodConfig, Shard, ShardedVarBuilder, UnquantLinear,
};

use super::config::{LayerVisit, TextConfig};
use crate::{
    device_map::DeviceMapper,
    kv_cache::{
        HybridCache, HybridCacheConfig, HybridLayerCache, HybridLayerType, KvCache,
        RecurrentLayerConfig, RecurrentStateSpec,
    },
    paged_attention::{load_fp8_attention_scales, ModelConfigMetadata, PagedAttention},
    pipeline::{
        text_models_inputs_processor::PagedAttentionInputMetadata, EitherCache,
        ModelForwardContext, NormalLoadingMetadata, RecurrentBatchKind,
    },
    speculative::{
        hybrid_state::narrow_spec_graph_tensor, SpeculativeCommitRow, SpeculativeGraphState,
    },
    utils::{progress::NiceProgressBar, unvarbuilder::UnVarBuilder},
};

// HF builds the block residual norms with the default eps, not `rms_norm_eps`.
const BLOCK_RESIDUAL_EPS: f64 = 1e-6;
const L2_CLIP_EPS: f64 = 1e-6;
const ROUTER_NORM_MIN: f32 = 1e-20;
const NVFP4_VALUES_PER_BYTE: usize = 2;
const NVFP4_GROUP: usize = 16;
const MXFP8_GROUP: usize = 32;
// Per-expert adapter module names (gate, up, down) for adapters that address experts individually.
const EXPERT_LORA_MODULES: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];
// Transient attention logits per query chunk, in f32 elements.
pub(crate) const ATTENTION_CHUNK_ELEMS: usize = 1 << 28;
// Queries per fused attention launch in windowed layers; larger chunks compute more masked keys.
pub(crate) const SLIDING_QUERY_CHUNK: usize = 256;
const CONVS_PER_VISIT: usize = 4;
// `ones` is the unit weight of the fused kernel, one entry per normalized channel.
fn unweighted_rms_norm(xs: &Tensor, ones: &Tensor, eps: f64) -> Result<Tensor> {
    crate::ops::rms_norm(
        &xs.to_dtype(DType::F32)?,
        &ones.to_device(xs.device())?,
        eps as f32,
    )
}

fn unit_weight(size: usize, device: &Device) -> Result<Tensor> {
    Tensor::ones(size, DType::F32, device)
}

pub(super) struct Norm {
    weight: Tensor,
    eps: f64,
}

impl Norm {
    fn new(size: usize, eps: f64, vb: ShardedVarBuilder) -> Result<Self> {
        let weight = vb.get_with_hints_dtype(size, "weight", Default::default(), DType::F32)?;
        Ok(Self { weight, eps })
    }

    pub(super) fn from_weight(weight: &Tensor, eps: f64) -> Result<Self> {
        Ok(Self {
            weight: weight.to_dtype(DType::F32)?,
            eps,
        })
    }

    pub(super) fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        crate::ops::rms_norm(&xs.to_dtype(DType::F32)?, &self.weight, self.eps as f32)
    }
}

fn add_raw_weight(uvb: &UnVarBuilder, name: &str, layer: &Arc<dyn QuantMethod>) {
    if let Some((weight, _)) = layer.unquant_weight_bias() {
        uvb.add_tensor(name, weight);
    }
}

fn l2_clip(xs: &Tensor, threshold: f64) -> Result<Tensor> {
    let norm = xs.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?;
    let factor = ((norm + L2_CLIP_EPS)?.recip()? * threshold)?.minimum(1f32)?;
    xs.broadcast_mul(&factor)
}

// Mixes a set of residual blocks into one state per learned query.
struct BlockResidual {
    // [num_queries, hidden]
    query: Tensor,
    ones: Tensor,
}

impl BlockResidual {
    fn new(query: Tensor) -> Result<Self> {
        let query = match query.rank() {
            1 => query.unsqueeze(0)?,
            _ => query,
        };
        Ok(Self {
            ones: unit_weight(query.dim(D::Minus1)?, query.device())?,
            query: query.to_dtype(DType::F32)?,
        })
    }

    // `normed_blocks` are already RMS normalized; returns [batch, seq, num_queries, hidden] in f32.
    fn forward(&self, normed_blocks: &[Tensor], partial: &Tensor) -> Result<Tensor> {
        let partial = unweighted_rms_norm(partial, &self.ones, BLOCK_RESIDUAL_EPS)?;
        let mut sources = Vec::with_capacity(normed_blocks.len() + 1);
        for block in normed_blocks {
            sources.push(block.to_device(partial.device())?);
        }
        sources.push(partial);
        let stacked = Tensor::stack(&sources, 2)?;
        let hidden = stacked.dim(D::Minus1)?;
        let query = self.query.to_device(stacked.device())?;
        let logits = (stacked.broadcast_matmul(&query.t()?)? * (hidden as f64).powf(-0.5))?;
        let weights = candle_nn::ops::softmax(&logits, 2)?;
        weights.transpose(2, 3)?.matmul(&stacked)
    }

    fn single(&self, normed_blocks: &[Tensor], partial: &Tensor) -> Result<Tensor> {
        self.forward(normed_blocks, partial)?.squeeze(2)
    }
}

struct MessageGate {
    down: Arc<dyn QuantMethod>,
    // [rank, 2 * hidden]: forget columns, then gain columns
    forget_gain: Tensor,
    hidden: usize,
    dtype: DType,
}

impl MessageGate {
    fn new(cfg: &TextConfig, rank: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let down = vb.get((rank, 2 * hidden), "down_weight")?;
        let load = |name: &str| {
            vb.get_with_hints_dtype((hidden, rank), name, Default::default(), DType::F32)?
                .t()?
                .contiguous()
        };
        Ok(Self {
            down: Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
                Linear::new(down, None),
            ))?),
            forget_gain: Tensor::cat(&[load("forget_weight")?, load("gain_weight")?], 1)?,
            hidden,
            dtype: vb.dtype(),
        })
    }

    fn residual_tensors(&self) -> Result<Vec<(String, Tensor)>> {
        let uvb = UnVarBuilder::new();
        add_raw_weight(&uvb, "down_weight", &self.down);
        for (index, name) in ["forget_weight", "gain_weight"].into_iter().enumerate() {
            let weight = self
                .forget_gain
                .narrow(1, index * self.hidden, self.hidden)?;
            uvb.add_tensor(name, weight.t()?.contiguous()?);
        }
        Ok(uvb.to_safetensors())
    }

    // `hidden` is f32; `normed` and `message.1` are the unweighted RMS norms of `hidden` and `message.0`.
    fn forward(
        &self,
        hidden: &Tensor,
        normed: &Tensor,
        message: &(Tensor, Tensor),
    ) -> Result<Tensor> {
        let pair = Tensor::cat(&[normed, &message.1], D::Minus1)?;
        let low_rank = self
            .down
            .forward(&pair.to_dtype(self.dtype)?)?
            .to_dtype(DType::F32)?;
        let gates = low_rank.broadcast_matmul(&self.forget_gain)?.tanh()?;
        let forget = gates.narrow(D::Minus1, 0, self.hidden)?;
        let gain = gates.narrow(D::Minus1, self.hidden, self.hidden)?;
        (hidden - forget * hidden)? + gain * &message.0
    }
}

// Messages of one loop layer, [batch, seq, 4, hidden] in f32, raw and RMS normalized.
struct Messages {
    raw: Tensor,
    normed: Tensor,
}

impl Messages {
    fn stream(&self, index: usize) -> Result<(Tensor, Tensor)> {
        Ok((
            self.raw.narrow(2, index, 1)?.squeeze(2)?,
            self.normed.narrow(2, index, 1)?.squeeze(2)?,
        ))
    }
}

enum ShortConvKind {
    // [kernel, channels], index 0 is the oldest tap
    Static(Tensor),
    Dynamic {
        // [kernel, channels], index 0 is the current token
        static_weight: Tensor,
        weight_proj: Arc<dyn QuantMethod>,
        heads: usize,
    },
}

struct ShortConv {
    kind: ShortConvKind,
    // [kernel, channels] oldest tap first, with the residual and the output scale folded in
    taps: Tensor,
    // lags in oldest-first order
    lag_order: Tensor,
    scale: f64,
    channels: usize,
    kernel: usize,
}

// Folds `out = (x + sum(taps)) / scale` into the taps; the last row multiplies the current token.
fn fold_taps(oldest_first: &Tensor, scale: f64) -> Result<Tensor> {
    let (kernel, channels) = oldest_first.dims2()?;
    let residual = Tensor::cat(
        &[
            Tensor::zeros((kernel - 1, channels), DType::F32, oldest_first.device())?,
            Tensor::ones((1, channels), DType::F32, oldest_first.device())?,
        ],
        0,
    )?;
    (oldest_first + residual)? / scale
}

fn lag_order(kernel: usize, device: &Device) -> Result<Tensor> {
    Tensor::from_vec((0..kernel as u32).rev().collect(), kernel, device)
}

impl ShortConv {
    fn new_static(channels: usize, kernel: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let weight = vb
            .get_with_hints_dtype(
                (channels, 1, kernel),
                "weight",
                Default::default(),
                DType::F32,
            )?
            .squeeze(1)?
            .t()?
            .contiguous()?;
        let scale = ((kernel + 1) as f64).sqrt();
        Ok(Self {
            taps: fold_taps(&weight, scale)?,
            lag_order: lag_order(kernel, vb.device())?,
            kind: ShortConvKind::Static(weight),
            scale,
            channels,
            kernel,
        })
    }

    fn new_dynamic(
        channels: usize,
        input_size: usize,
        heads: usize,
        kernel: usize,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let static_weight = vb.get_with_hints_dtype(
            (kernel, channels),
            "static_w",
            Default::default(),
            DType::F32,
        )?;
        let weight_proj = vb.get((heads * kernel, input_size), "weight_proj")?;
        let scale = ((2 * kernel + 1) as f64).sqrt();
        let lag_order = lag_order(kernel, vb.device())?;
        Ok(Self {
            taps: fold_taps(&static_weight.index_select(&lag_order, 0)?, scale)?,
            lag_order,
            scale,
            kind: ShortConvKind::Dynamic {
                static_weight,
                weight_proj: Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
                    Linear::new(weight_proj, None),
                ))?),
                heads,
            },
            channels,
            kernel,
        })
    }

    fn residual_tensors(&self) -> Result<Vec<(String, Tensor)>> {
        let uvb = UnVarBuilder::new();
        match &self.kind {
            ShortConvKind::Static(weight) => {
                uvb.add_tensor("weight", weight.t()?.unsqueeze(1)?.contiguous()?);
            }
            ShortConvKind::Dynamic {
                static_weight,
                weight_proj,
                ..
            } => {
                uvb.add_tensor("static_w", static_weight.clone());
                add_raw_weight(&uvb, "weight_proj", weight_proj);
            }
        }
        Ok(uvb.to_safetensors())
    }

    // `state` enters as the previous `kernel - 1` inputs [batch, kernel - 1, channels] and leaves with `xs` appended.
    fn forward(&self, xs: &Tensor, dynamic_input: &Tensor, state: &mut Tensor) -> Result<Tensor> {
        let (batch, seq_len, _) = xs.dims3()?;
        let context = Tensor::cat(&[&*state, &xs.to_dtype(DType::F32)?], 1)?;
        *state = context.clone();
        let ShortConvKind::Dynamic {
            weight_proj, heads, ..
        } = &self.kind
        else {
            if seq_len == 1 {
                return context.broadcast_mul(&self.taps)?.sum_keepdim(1);
            }
            let mut out = context
                .narrow(1, 0, seq_len)?
                .broadcast_mul(&self.taps.get(0)?)?;
            for tap in 1..self.kernel {
                let window = context.narrow(1, tap, seq_len)?;
                out = (out + window.broadcast_mul(&self.taps.get(tap)?)?)?;
            }
            return Ok(out);
        };
        let head_channels = self.channels / heads;
        // [batch, seq, heads, kernel], oldest tap first
        let dynamic = (weight_proj
            .forward(dynamic_input)?
            .to_dtype(DType::F32)?
            .reshape((batch, seq_len, *heads, self.kernel))?
            .index_select(&self.lag_order, D::Minus1)?
            / self.scale)?;
        let taps = self.taps.reshape((self.kernel, *heads, head_channels))?;
        if seq_len == 1 {
            let weights = dynamic
                .reshape((batch, *heads, self.kernel))?
                .transpose(1, 2)?
                .unsqueeze(D::Minus1)?
                .broadcast_add(&taps)?;
            return context
                .reshape((batch, self.kernel, *heads, head_channels))?
                .mul(&weights)?
                .sum_keepdim(1)?
                .reshape((batch, 1, self.channels));
        }
        let mut out: Option<Tensor> = None;
        for tap in 0..self.kernel {
            let weights = dynamic
                .narrow(D::Minus1, tap, 1)?
                .broadcast_add(&taps.get(tap)?)?;
            let term = context
                .narrow(1, tap, seq_len)?
                .reshape((batch, seq_len, *heads, head_channels))?
                .mul(&weights)?;
            out = Some(match out {
                Some(out) => (out + term)?,
                None => term,
            });
        }
        out.expect("kernel is non-empty")
            .reshape((batch, seq_len, self.channels))
    }
}

struct Experts {
    gate_up: Arc<dyn QuantMethod>,
    down: Arc<dyn QuantMethod>,
    num_experts: usize,
    layout: GateUpLayout,
    gate_softcap: f32,
    up_softcap: f32,
    lora_site: Option<Arc<LoraExpertSiteHandle>>,
}

// One stacked expert projection: its packed checkpoint tensor and its name as a plain linear.
#[derive(Clone, Copy)]
struct ExpertProjection {
    packed: &'static str,
    linear: &'static str,
    out_dim: usize,
    in_dim: usize,
}

fn load_expert_projection(
    vb: &ShardedVarBuilder,
    proj: ExpertProjection,
    experts: usize,
) -> Result<Arc<dyn QuantMethod>> {
    let ExpertProjection {
        packed: name,
        linear,
        out_dim,
        in_dim,
    } = proj;
    let key = format!("{}.{linear}", vb.prefix());
    let isq = |layer: Arc<dyn QuantMethod>| {
        mistralrs_quant::apply_immediate_isq_with_key(
            layer,
            vb.pp(linear),
            Some(key.clone()),
            Some(Shard::default()),
        )
    };
    if let Some(source) = vb.weight_source() {
        let device = mistralrs_quant::weight_source_load_device(vb);
        if let Some(layer) = source.load_linear(&key, &device, Shard::default())? {
            return isq(layer);
        }
    }
    let amax_name = format!("{name}_amax");
    let scale_name = format!("{name}_scale");
    if vb.contains_tensor(&amax_name) {
        // Metal has no NVFP4 kernels and reads these parts on the host.
        let target = vb.device().clone();
        let vb = if target.is_metal() {
            vb.clone().set_device(Device::Cpu)
        } else {
            vb.clone()
        };
        let weight = vb.get_with_hints_dtype(
            (experts, out_dim, in_dim / NVFP4_VALUES_PER_BYTE),
            name,
            Default::default(),
            DType::U8,
        )?;
        let scales = vb.get_with_hints_dtype(
            (experts, out_dim, in_dim / NVFP4_GROUP),
            &scale_name,
            Default::default(),
            DType::F8E4M3,
        )?;
        let amax = vb.get_with_hints_dtype(experts, &amax_name, Default::default(), DType::F32)?;
        let denominator = vb.get_with_hints_dtype(
            1,
            &format!("{name}_outer_scale_denominator"),
            Default::default(),
            DType::F32,
        )?;
        let global_scales = amax
            .broadcast_div(&denominator)?
            .unsqueeze(1)?
            .broadcast_as((experts, out_dim))?
            .contiguous()?;
        return isq(mistralrs_quant::nvfp4_linear_on(
            Nvfp4LayerParts {
                weight,
                scales,
                global_scales,
                input_scale: None,
                activation: Nvfp4ActivationMode::None,
                bias: None,
                dtype: vb.dtype(),
            },
            &target,
        )?);
    }
    if vb.contains_tensor(&scale_name) {
        let weight = vb.get_with_hints_dtype(
            (experts, out_dim, in_dim),
            name,
            Default::default(),
            DType::F8E4M3,
        )?;
        let scales = vb.get_with_hints_dtype(
            (experts, out_dim, in_dim / MXFP8_GROUP),
            &scale_name,
            Default::default(),
            DType::U8,
        )?;
        return isq(mistralrs_quant::mxfp8_expert_linear(
            weight,
            scales,
            vb.dtype(),
        )?);
    }
    let weight = vb.get((experts, out_dim, in_dim), name)?;
    isq(Arc::new(UnquantLinear::new(
        QuantMethodConfig::Unquantized(Linear::new(weight, None)),
    )?))
}

impl Experts {
    fn new(cfg: &TextConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let (experts, hidden, intermediate) =
            (cfg.n_routed_experts, cfg.hidden_size, cfg.intermediate_size);
        let layout = if cfg.expert_gate_up_split {
            GateUpLayout::Split
        } else {
            GateUpLayout::Interleaved
        };
        let lora_site = vb
            .lora_registry()
            .map(|registry| {
                let spec = LoraExpertSiteSpec::new(
                    experts,
                    hidden,
                    intermediate,
                    LoraExpertProjectionNames::new(
                        EXPERT_LORA_MODULES[0],
                        EXPERT_LORA_MODULES[1],
                        EXPERT_LORA_MODULES[2],
                    ),
                    Shard::default(),
                    Shard::default(),
                )?
                .with_gate_up_order(match layout {
                    GateUpLayout::Split => LoraGateUpOrder::Concatenated,
                    GateUpLayout::Interleaved => LoraGateUpOrder::Interleaved,
                })
                // transformers de-interleaves w13_weight into gate_up_proj, so adapters see all gates first.
                .with_adapter_gate_up_order(LoraGateUpOrder::Concatenated);
                registry.register_expert(
                    LoraSiteKey::new(vb.prefix()),
                    spec,
                    vb.dtype(),
                    vb.device().clone(),
                )
            })
            .transpose()?;
        Ok(Self {
            gate_up: load_expert_projection(
                &vb,
                ExpertProjection {
                    packed: "w13_weight",
                    linear: "gate_up_proj",
                    out_dim: 2 * intermediate,
                    in_dim: hidden,
                },
                experts,
            )?,
            down: load_expert_projection(
                &vb,
                ExpertProjection {
                    packed: "w2_weight",
                    linear: "down_proj",
                    out_dim: hidden,
                    in_dim: intermediate,
                },
                experts,
            )?,
            layout,
            num_experts: experts,
            gate_softcap: cfg.mlp_gate_softcap as f32,
            up_softcap: cfg.mlp_up_softcap as f32,
            lora_site,
        })
    }

    // xs: [tokens, hidden]; returns the weighted expert sum in f32.
    fn forward(&self, xs: &Tensor, weights: &Tensor, ids: &Tensor) -> Result<Tensor> {
        let lora = self
            .lora_site
            .as_ref()
            .map(LoraExpertExecution::current)
            .transpose()?
            .flatten();
        let out = RoutedPackedExperts {
            gate_up: self.gate_up.as_ref(),
            down: self.down.as_ref(),
            num_experts: self.num_experts,
            layout: self.layout,
            lora: lora.as_ref(),
        }
        .forward(xs, ids, &|gate_up, layout| {
            mistralrs_quant::softcap_swiglu(gate_up, self.gate_softcap, self.up_softcap, layout)
        })?
        .to_dtype(DType::F32)?;
        out.broadcast_mul(&weights.unsqueeze(D::Minus1)?)?.sum(1)
    }
}

struct Moe {
    router: Linear,
    router_bias: Tensor,
    experts: Experts,
    router_config: crate::ops::MoeRouterTopKConfig,
}

impl Moe {
    fn new(cfg: &TextConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let vb_gate = vb.pp("gate");
        let router = vb_gate.get_with_hints_dtype(
            (cfg.n_routed_experts, cfg.hidden_size),
            "weight",
            Default::default(),
            DType::F32,
        )?;
        let router_bias = vb_gate.get_with_hints_dtype(
            cfg.n_routed_experts,
            "bias",
            Default::default(),
            DType::F32,
        )?;
        Ok(Self {
            router: Linear::new(router, None),
            router_bias,
            experts: Experts::new(cfg, vb.pp("experts"))?,
            router_config: crate::ops::MoeRouterTopKConfig {
                top_k: cfg.num_experts_per_tok,
                score_function: crate::ops::MoeRouterScoreFunction::Sigmoid,
                selected_weight: crate::ops::MoeRouterSelectedWeight::Score,
                renormalize: true,
                norm_min: ROUTER_NORM_MIN,
                output_scale: cfg.route_scale as f32,
                logit_clip: None,
            },
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (batch, seq_len, hidden) = xs.dims3()?;
        let flat = xs.reshape(((), hidden))?;
        let logits = crate::layers::router_linear(&self.router, &flat.to_dtype(DType::F32)?)?;
        let topk = crate::ops::moe_router_topk(
            &logits,
            self.router_config,
            Some(&self.router_bias),
            None,
        )?;
        self.experts
            .forward(&flat, &topk.values.to_dtype(DType::F32)?, &topk.indices)?
            .reshape((batch, seq_len, hidden))
    }
}

#[derive(Default)]
pub(super) struct ForwardScratch {
    // [batch, seq, 1, 1] query scale for the log-scaled layers, absent while every position is below the floor
    log_scale: Option<Tensor>,
    // query blocks of this prefill per cache device, shared by every layer visit
    prefill_plans: HashMap<(candle_core::DeviceLocation, usize), mistralrs_quant::PagedPrefillPlan>,
}

impl ForwardScratch {
    fn prefill_plan(
        &mut self,
        kv_lens: &[usize],
        seq_len: usize,
        group: usize,
        device: &Device,
    ) -> Result<&mistralrs_quant::PagedPrefillPlan> {
        match self.prefill_plans.entry((device.location(), group)) {
            std::collections::hash_map::Entry::Occupied(plan) => Ok(plan.into_mut()),
            std::collections::hash_map::Entry::Vacant(slot) => {
                let sequences = kv_lens
                    .iter()
                    .enumerate()
                    .map(|(row, &kv_len)| mistralrs_quant::PagedPrefillSequence {
                        first_token: row * seq_len,
                        queries: seq_len,
                        context: kv_len - seq_len,
                        table_row: row,
                    })
                    .collect::<Vec<_>>();
                Ok(slot.insert(mistralrs_quant::PagedPrefillPlan::new(
                    &sequences, group, device,
                )?))
            }
        }
    }
}

fn cache_block_tables(
    metadata: &PagedAttentionInputMetadata,
    location: candle_core::DeviceLocation,
) -> Result<&Tensor> {
    [&metadata.full_block_tables, &metadata.block_tables]
        .into_iter()
        .find_map(|tables| tables.as_ref()?.get(&location))
        .ok_or_else(|| candle_core::Error::msg("Inkling2 paged attention has no block tables"))
}

struct Attention {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    r_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    gate_proj: Arc<dyn QuantMethod>,
    sink_proj: Arc<dyn QuantMethod>,
    q_scale: Tensor,
    rel_scale: Tensor,
    // [d_rel, extent]
    rel_table: Tensor,
    k_conv: ShortConv,
    v_conv: ShortConv,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    window: Option<usize>,
    log_scaling: bool,
    qk_clip: f64,
    rel_clip: f64,
    value_eps: f64,
    value_ones: Tensor,
    dtype: DType,
    paged_attn: Option<PagedAttention>,
}

enum VisitKv<'a> {
    Eager(&'a mut KvCache),
    Paged(PagedKv<'a>),
}

struct PagedKv<'a> {
    key_cache: Tensor,
    value_cache: Tensor,
    metadata: &'a PagedAttentionInputMetadata,
    // keys per sequence once this forward is written; stale when a decode graph replays
    kv_lens: &'a [usize],
    decode: bool,
}

// The paged cache of one prefill visit once its new keys and values are written.
struct CachedKv<'a> {
    key_cache: &'a Tensor,
    value_cache: &'a Tensor,
    metadata: &'a PagedAttentionInputMetadata,
    kv_lens: &'a [usize],
}

fn note_in_place_prefill_declined() {
    static DECLINED: std::sync::Once = std::sync::Once::new();
    DECLINED.call_once(|| {
        tracing::info!(
            "Inkling2 prefill attention: no in-place paged kernel covers this device and cache, gathering instead."
        );
    });
}

#[derive(Clone, Copy)]
struct AttentionTensors<'a> {
    q: &'a Tensor,
    k: &'a Tensor,
    v: &'a Tensor,
    rel: &'a Tensor,
    sinks: &'a Tensor,
}

struct AttentionInputs<'a> {
    query: &'a Tensor,
    key: &'a Tensor,
    value: &'a Tensor,
}

impl Attention {
    fn new(cfg: &TextConfig, layer_idx: usize, vb: ShardedVarBuilder, paged: bool) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let sliding = cfg.is_sliding(layer_idx);
        let heads = cfg.num_heads(layer_idx);
        let kv_heads = cfg.num_kv_heads(layer_idx);
        let head_dim = cfg.layer_head_dim(layer_idx);
        let extent = if sliding {
            cfg.sliding_window_size
        } else {
            cfg.rel_extent
        };
        let linear = |out_dim: usize, in_dim: usize, name: &str| {
            mistralrs_quant::linear_no_bias(in_dim, out_dim, &None, vb.pp(name))
        };
        let f32_param = |shape: (usize, usize), path: ShardedVarBuilder, name: &str| {
            path.get_with_hints_dtype(shape, name, Default::default(), DType::F32)
        };
        let kv_dim = kv_heads * head_dim;
        #[cfg(cuda_cutile)]
        if paged && vb.device().is_cuda() {
            mistralrs_quant::cutile::register_paged_prefill_shape(
                mistralrs_quant::cutile::PagedPrefillShape {
                    dtype: vb.dtype(),
                    heads,
                    kv_heads,
                    head_dim,
                    block_size: crate::paged_attention::DEFAULT_PAGED_ATTENTION_BLOCK_SIZE,
                    layout: mistralrs_quant::PagedKvLayout::Standard,
                    window: sliding.then_some(cfg.sliding_window_size),
                    extent,
                    sinks: true,
                },
            );
        }
        let (k_conv, v_conv) = if sliding {
            (
                ShortConv::new_static(kv_dim, cfg.sconv_kernel_size, vb.pp("k_sconv"))?,
                ShortConv::new_static(kv_dim, cfg.sconv_kernel_size, vb.pp("v_sconv"))?,
            )
        } else {
            let dynamic = |name: &str| {
                ShortConv::new_dynamic(kv_dim, hidden, kv_heads, cfg.sconv_kernel_size, vb.pp(name))
            };
            (dynamic("k_sconv")?, dynamic("v_sconv")?)
        };
        Ok(Self {
            q_proj: linear(heads * head_dim, hidden, "wq_du")?,
            k_proj: linear(kv_dim, hidden, "wk_dv")?,
            v_proj: linear(kv_dim, hidden, "wv_dv")?,
            r_proj: linear(heads * cfg.d_rel, hidden, "wr_du")?,
            o_proj: linear(hidden, heads * head_dim, "wo_ud")?,
            gate_proj: linear(heads * head_dim, hidden, "gate_attn")?,
            sink_proj: linear(heads, hidden, "attn_sink_proj")?,
            q_scale: f32_param((heads, head_dim), vb.pp("q_l2_clip"), "scale")?,
            rel_scale: f32_param((heads, cfg.d_rel), vb.pp("rel_l2_clip"), "scale")?,
            rel_table: f32_param((cfg.d_rel, extent), vb.pp("rel_logits_proj"), "proj")?,
            k_conv,
            v_conv,
            heads,
            kv_heads,
            head_dim,
            window: sliding.then_some(cfg.sliding_window_size),
            log_scaling: !sliding,
            qk_clip: cfg.qk_l2_clip_threshold,
            rel_clip: cfg.rel_l2_clip_threshold,
            value_eps: cfg.rms_norm_eps,
            value_ones: unit_weight(head_dim, vb.device())?,
            dtype: vb.dtype(),
            paged_attn: paged
                .then(|| {
                    PagedAttention::new_with_fp8_attention_scales(
                        head_dim,
                        vb.device(),
                        None,
                        load_fp8_attention_scales(&vb)?,
                    )
                })
                .transpose()?,
        })
    }

    fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    fn residual_tensors(&self) -> Result<Vec<(String, Tensor)>> {
        let uvb = UnVarBuilder::new();
        for (name, proj) in [
            ("wq_du", &self.q_proj),
            ("wk_dv", &self.k_proj),
            ("wv_dv", &self.v_proj),
            ("wr_du", &self.r_proj),
            ("wo_ud", &self.o_proj),
            ("gate_attn", &self.gate_proj),
            ("attn_sink_proj", &self.sink_proj),
        ] {
            uvb.pp(name).add(proj);
        }
        uvb.pp("q_l2_clip")
            .add_tensor("scale", self.q_scale.clone());
        uvb.pp("rel_l2_clip")
            .add_tensor("scale", self.rel_scale.clone());
        uvb.pp("rel_logits_proj")
            .add_tensor("proj", self.rel_table.clone());
        uvb.pp("k_sconv").extend(self.k_conv.residual_tensors()?);
        uvb.pp("v_sconv").extend(self.v_conv.residual_tensors()?);
        Ok(uvb.to_safetensors())
    }

    // Projects, scales and clips per-head states: [batch, seq, heads, dim] in f32.
    fn scaled_clip(
        &self,
        projected: &Tensor,
        scale: &Tensor,
        threshold: f64,
        scratch: &ForwardScratch,
    ) -> Result<Tensor> {
        let (batch, seq_len, _) = projected.dims3()?;
        let states = projected
            .to_dtype(DType::F32)?
            .reshape((batch, seq_len, self.heads, ()))?
            .broadcast_mul(scale)?;
        let states = l2_clip(&states, threshold)?;
        match (&scratch.log_scale, self.log_scaling) {
            (Some(log_scale), true) => states.broadcast_mul(log_scale),
            _ => Ok(states),
        }
    }

    fn forward(
        &self,
        inputs: AttentionInputs<'_>,
        kv: VisitKv<'_>,
        conv_states: &mut [Tensor],
        scratch: &mut ForwardScratch,
    ) -> Result<Tensor> {
        let (batch, seq_len, _) = inputs.query.dims3()?;
        let q = self
            .scaled_clip(
                &self.q_proj.forward(inputs.query)?,
                &self.q_scale,
                self.qk_clip,
                scratch,
            )?
            .to_dtype(self.dtype)?
            .transpose(1, 2)?;
        let k = self.k_conv.forward(
            &self.k_proj.forward(inputs.key)?,
            inputs.key,
            &mut conv_states[0],
        )?;
        let k = l2_clip(
            &k.reshape((batch, seq_len, self.kv_heads, self.head_dim))?,
            self.qk_clip,
        )?
        .to_dtype(self.dtype)?
        .transpose(1, 2)?
        .contiguous()?;
        let v = self.v_conv.forward(
            &self.v_proj.forward(inputs.value)?,
            inputs.value,
            &mut conv_states[1],
        )?;
        let v = unweighted_rms_norm(
            &v.reshape((batch, seq_len, self.kv_heads, self.head_dim))?,
            &self.value_ones,
            self.value_eps,
        )?
        .to_dtype(self.dtype)?
        .transpose(1, 2)?
        .contiguous()?;
        // [batch, heads, seq, extent], bias per backward distance
        let rel = self
            .scaled_clip(
                &self.r_proj.forward(inputs.query)?,
                &self.rel_scale,
                self.rel_clip,
                scratch,
            )?
            .broadcast_matmul(&self.rel_table)?
            .transpose(1, 2)?;
        let sinks = self
            .sink_proj
            .forward(inputs.query)?
            .to_dtype(DType::F32)?
            .transpose(1, 2)?
            .unsqueeze(D::Minus1)?;

        let attended = match kv {
            VisitKv::Eager(kv_cache) => {
                let (k, v) = kv_cache.append(&k, &v)?;
                self.attend_fused(&q, &k, &v, &rel, &sinks)?
            }
            VisitKv::Paged(paged) => self.attend_paged(
                AttentionTensors {
                    q: &q,
                    k: &k,
                    v: &v,
                    rel: &rel,
                    sinks: &sinks,
                },
                paged,
                scratch,
            )?,
        };
        let attended =
            attended
                .transpose(1, 2)?
                .reshape((batch, seq_len, self.heads * self.head_dim))?;
        let gate =
            candle_nn::ops::sigmoid(&self.gate_proj.forward(inputs.query)?.to_dtype(DType::F32)?)?;
        self.o_proj
            .forward(&(attended.to_dtype(DType::F32)? * gate)?.to_dtype(self.dtype)?)
    }

    // Keys and values of the sequences behind `rows`, read back from the paged cache.
    fn attend_paged<'a>(
        &self,
        tensors: AttentionTensors<'_>,
        paged: PagedKv<'a>,
        scratch: &mut ForwardScratch,
    ) -> Result<Tensor> {
        let AttentionTensors {
            q,
            k,
            v,
            rel,
            sinks,
        } = tensors;
        let Some(paged_attn) = &self.paged_attn else {
            candle_core::bail!("Inkling2 was loaded without paged attention");
        };
        let (batch, _, seq_len, _) = q.dims4()?;
        let (mut key_cache, mut value_cache) = (paged.key_cache, paged.value_cache);
        let cache_device = key_cache.device().clone();
        paged_attn.write_cache(
            &k.transpose(1, 2)?.contiguous()?.to_device(&cache_device)?,
            &v.transpose(1, 2)?.contiguous()?.to_device(&cache_device)?,
            &mut key_cache,
            &mut value_cache,
            paged.metadata,
        )?;
        if !paged.decode {
            let cached = CachedKv {
                key_cache: &key_cache,
                value_cache: &value_cache,
                metadata: paged.metadata,
                kv_lens: paged.kv_lens,
            };
            if let Some(attended) = self.attend_in_place(&tensors, cached, scratch)? {
                return Ok(attended);
            }
            if paged.kv_lens.iter().all(|&len| len == seq_len) {
                return self.attend_fused(q, k, v, rel, sinks);
            }
        }
        let location = cache_device.location();
        let metadata = paged.metadata;
        let on_cache_device = |maps: &'a Option<HashMap<candle_core::DeviceLocation, Tensor>>| {
            maps.as_ref()?.get(&location)
        };
        let tables = cache_block_tables(metadata, location)?;
        let context_lens = on_cache_device(&metadata.full_context_lens)
            .or_else(|| on_cache_device(&metadata.context_lens));
        let Some(block_size) = metadata.block_size else {
            candle_core::bail!("Inkling2 paged attention has no block size");
        };
        // One table row and context length per query: every row decodes as its own sequence, drafts included.
        let rows = batch * seq_len;
        if let Some(context_lens) = context_lens.filter(|lens| lens.elem_count() == rows) {
            let per_row = |xs: &Tensor| match seq_len {
                1 => xs.squeeze(2),
                _ => xs.transpose(1, 2)?.contiguous()?.flatten(0, 1),
            };
            let decode = mistralrs_quant::PagedRelativeSinkDecode {
                query: &per_row(q)?,
                key_cache: &key_cache,
                value_cache: &value_cache,
                block_tables: tables,
                context_lens,
                rel: &per_row(rel)?,
                sinks: &per_row(sinks)?.reshape((rows, self.heads))?,
                scale: (self.head_dim as f32).powf(-0.5),
                window: self.window,
                // the table capacity bounds every context without reading host lengths
                max_context: tables.dim(1)? * block_size,
            };
            if tables.dim(0)? == rows && decode.supported() {
                return decode
                    .forward()?
                    .reshape((batch, seq_len, self.heads, self.head_dim))?
                    .transpose(1, 2);
            }
        }
        // the gather below sizes itself from host lengths, which a captured graph would freeze
        #[cfg(feature = "cuda")]
        if let Device::Cuda(device) = q.device() {
            if paged.decode && mistralrs_quant::cuda_memory::stream_capturing(device) {
                candle_core::bail!("Inkling2 paged decode kernel does not cover this KV cache");
            }
        }
        let rows_per_sequence = tables.dim(0)? / batch;
        let mut outputs = Vec::with_capacity(batch);
        for (row, &kv_len) in paged.kv_lens.iter().enumerate() {
            let past = kv_len - seq_len;
            // sliding layers only read the blocks their window reaches
            let first_block = self
                .window
                .map_or(0, |window| past.saturating_sub(window - 1) / block_size);
            let cached = past - first_block * block_size;
            let (mut k, mut v) = (k.narrow(0, row, 1)?, v.narrow(0, row, 1)?);
            if cached > 0 {
                let table = tables
                    .narrow(0, row * rows_per_sequence, 1)?
                    .narrow(1, first_block, cached.div_ceil(block_size))?
                    .contiguous()?;
                let (past_k, past_v) = paged_attn.gather_kv(
                    &key_cache,
                    &value_cache,
                    &table,
                    &[cached],
                    self.dtype,
                )?;
                let unpack =
                    |packed: Tensor| packed.transpose(0, 1)?.unsqueeze(0)?.to_device(q.device());
                k = Tensor::cat(&[unpack(past_k)?, k], 2)?;
                v = Tensor::cat(&[unpack(past_v)?, v], 2)?;
            }
            outputs.push(self.attend_fused(
                &q.narrow(0, row, 1)?,
                &k,
                &v,
                &rel.narrow(0, row, 1)?,
                &sinks.narrow(0, row, 1)?,
            )?);
        }
        match outputs.len() {
            1 => Ok(outputs.remove(0)),
            _ => Tensor::cat(&outputs, 0),
        }
    }

    // One launch reads cached and new keys in place from the blocks; `None` when no kernel covers the visit.
    fn attend_in_place(
        &self,
        tensors: &AttentionTensors<'_>,
        cached: CachedKv<'_>,
        scratch: &mut ForwardScratch,
    ) -> Result<Option<Tensor>> {
        let device = cached.key_cache.device();
        if !mistralrs_quant::PagedPrefillPlan::available(device) {
            if device.is_cuda() {
                note_in_place_prefill_declined();
            }
            return Ok(None);
        }
        let (batch, _, seq_len, _) = tensors.q.dims4()?;
        let tables = cache_block_tables(cached.metadata, device.location())?;
        if tables.dim(0)? != batch || !tensors.q.device().same_device(device) {
            return Ok(None);
        }
        let plan =
            scratch.prefill_plan(cached.kv_lens, seq_len, self.heads / self.kv_heads, device)?;
        let per_token = |xs: &Tensor| xs.transpose(1, 2)?.flatten(0, 1);
        let query = per_token(tensors.q)?;
        let rel = per_token(tensors.rel)?;
        let sinks = per_token(tensors.sinks)?.squeeze(D::Minus1)?;
        let attention = mistralrs_quant::PagedPrefillAttention {
            query: &query,
            key_cache: cached.key_cache,
            value_cache: cached.value_cache,
            layout: mistralrs_quant::PagedKvLayout::of_key_cache(cached.key_cache),
            block_tables: tables,
            plan,
            rel: Some(&rel),
            sinks: Some(&sinks),
            scale: (self.head_dim as f32).powf(-0.5),
            window: self.window,
        };
        if !attention.supported() {
            note_in_place_prefill_declined();
            return Ok(None);
        }
        attention
            .forward()?
            .reshape((batch, seq_len, self.heads, self.head_dim))?
            .transpose(1, 2)
            .map(Some)
    }

    // Bias, mask, sink and softmax run as one pass over the raw query-key products.
    fn attend_fused(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        rel: &Tensor,
        sinks: &Tensor,
    ) -> Result<Tensor> {
        let (batch, _, query_len, _) = q.dims4()?;
        let key_len = k.dim(2)?;
        let past = key_len - query_len;
        let mut outputs = Vec::new();
        let mut start = 0;
        while start < query_len {
            let first_self = past + start;
            let remaining = query_len - start;
            let (key_start, chunk) = match self.window {
                Some(window) => (
                    (first_self + 1).saturating_sub(window),
                    remaining.min(SLIDING_QUERY_CHUNK),
                ),
                None => {
                    let budget = (ATTENTION_CHUNK_ELEMS / self.heads).max(1);
                    let mut chunk = remaining;
                    while chunk > 1 && chunk * (first_self + chunk) > budget {
                        chunk = chunk.div_ceil(2);
                    }
                    (0, chunk)
                }
            };
            let keys = first_self + chunk - key_start;
            let grouped = (batch, self.kv_heads, (), keys);
            let raw = q
                .narrow(2, start, chunk)?
                .contiguous()?
                .reshape((batch, self.kv_heads, (), self.head_dim))?
                .matmul(
                    &k.narrow(2, key_start, keys)?
                        .contiguous()?
                        .transpose(2, 3)?,
                )?
                .reshape((batch, self.heads, chunk, keys))?;
            let probs = mistralrs_quant::relative_sink_softmax(
                &raw,
                &rel.narrow(2, start, chunk)?,
                &sinks.narrow(2, start, chunk)?,
                mistralrs_quant::RelativeSinkSoftmax {
                    scale: (self.head_dim as f32).powf(-0.5),
                    first_distance: first_self - key_start,
                    window: self.window,
                },
            )?;
            outputs.push(
                probs
                    .reshape(grouped)?
                    .matmul(&v.narrow(2, key_start, keys)?.contiguous()?)?
                    .reshape((batch, self.heads, chunk, self.head_dim))?,
            );
            start += chunk;
        }
        match outputs.len() {
            1 => Ok(outputs.remove(0)),
            _ => Tensor::cat(&outputs, 2),
        }
    }
}

enum InputNorms {
    Shared(Norm),
    PerStream { q: Norm, k: Norm, v: Norm },
}

struct LoopGates {
    q: MessageGate,
    k: MessageGate,
    v: MessageGate,
    mlp: MessageGate,
    ones: Tensor,
    eps: f64,
}

impl LoopGates {
    fn normalize(&self, hidden: &Tensor) -> Result<Tensor> {
        unweighted_rms_norm(hidden, &self.ones, self.eps)
    }
}

struct DecoderLayer {
    attention_input: Option<BlockResidual>,
    mlp_input: BlockResidual,
    input_norms: InputNorms,
    attn: Attention,
    mlp_norm: Norm,
    mlp: Moe,
    attn_conv: ShortConv,
    mlp_conv: ShortConv,
    gates: Option<LoopGates>,
    is_block_boundary: bool,
    ones: Tensor,
    dtype: DType,
}

// Message streams in checkpoint order: query, key, value, mlp.
const MESSAGE_QUERY: usize = 0;
const MESSAGE_KEY: usize = 1;
const MESSAGE_VALUE: usize = 2;
const MESSAGE_MLP: usize = 3;

struct LayerState<'a> {
    normed_blocks: &'a [Tensor],
    messages: Option<&'a Messages>,
    kv: VisitKv<'a>,
    conv_states: &'a mut [Tensor],
    scratch: &'a mut ForwardScratch,
}

impl DecoderLayer {
    fn new(
        cfg: &TextConfig,
        layer_idx: usize,
        vb: ShardedVarBuilder,
        vb_queries: &ShardedVarBuilder,
        paged: bool,
    ) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let sliding = cfg.is_sliding(layer_idx);
        let query = |group: &str, index: usize, count: usize| {
            let vb = vb_queries.pp(group);
            let name = index.to_string();
            let query = if count == 1 {
                vb.get_with_hints_dtype(hidden, &name, Default::default(), DType::F32)
            } else {
                vb.get_with_hints_dtype((count, hidden), &name, Default::default(), DType::F32)
            }?;
            BlockResidual::new(query)
        };
        // `attn_queries.{i}` belongs to layer `i + 1`: the first layer reads the embeddings directly.
        let attention_input = (layer_idx > 0)
            .then(|| query("attn_queries", layer_idx - 1, if sliding { 1 } else { 3 }))
            .transpose()?;
        let input_norms = if sliding {
            InputNorms::Shared(Norm::new(hidden, cfg.rms_norm_eps, vb.pp("attn_norm"))?)
        } else {
            InputNorms::PerStream {
                q: Norm::new(hidden, cfg.rms_norm_eps, vb.pp("q_input_norm"))?,
                k: Norm::new(hidden, cfg.rms_norm_eps, vb.pp("k_input_norm"))?,
                v: Norm::new(hidden, cfg.rms_norm_eps, vb.pp("v_input_norm"))?,
            }
        };
        let gates = match (&cfg.loop_config, cfg.is_loop_layer(layer_idx)) {
            (Some(loop_cfg), true) => {
                let vb = vb.pp("controllers");
                let gate = |name: &str| MessageGate::new(cfg, loop_cfg.gate_rank, vb.pp(name));
                Some(LoopGates {
                    q: gate("attn")?,
                    k: gate("k")?,
                    v: gate("v")?,
                    mlp: gate("mlp")?,
                    ones: unit_weight(hidden, vb.device())?,
                    eps: cfg.rms_norm_eps,
                })
            }
            _ => None,
        };
        Ok(Self {
            attention_input,
            mlp_input: query("mlp_queries", layer_idx, 1)?,
            input_norms,
            attn: Attention::new(cfg, layer_idx, vb.pp("attn"), paged)?,
            mlp_norm: Norm::new(hidden, cfg.rms_norm_eps, vb.pp("mlp_norm"))?,
            mlp: Moe::new(cfg, vb.pp("mlp"))?,
            attn_conv: ShortConv::new_static(hidden, cfg.sconv_kernel_size, vb.pp("attn_sconv"))?,
            mlp_conv: ShortConv::new_static(hidden, cfg.sconv_kernel_size, vb.pp("mlp_sconv"))?,
            gates,
            is_block_boundary: layer_idx.is_multiple_of(cfg.n_layers_per_attn_res_block),
            ones: unit_weight(hidden, vb.device())?,
            dtype: vb.dtype(),
        })
    }

    fn residual_tensors(&self) -> Result<Vec<(String, Tensor)>> {
        let uvb = UnVarBuilder::new();
        uvb.pp("attn").extend(self.attn.residual_tensors()?);
        match &self.input_norms {
            InputNorms::Shared(norm) => uvb
                .pp("attn_norm")
                .add_tensor("weight", norm.weight.clone()),
            InputNorms::PerStream { q, k, v } => {
                for (name, norm) in [
                    ("q_input_norm", q),
                    ("k_input_norm", k),
                    ("v_input_norm", v),
                ] {
                    uvb.pp(name).add_tensor("weight", norm.weight.clone());
                }
            }
        }
        uvb.pp("mlp_norm")
            .add_tensor("weight", self.mlp_norm.weight.clone());
        let uvb_gate = uvb.pp("mlp").pp("gate");
        uvb_gate.add_tensor("weight", self.mlp.router.weight().clone());
        uvb_gate.add_tensor("bias", self.mlp.router_bias.clone());
        uvb.pp("attn_sconv")
            .extend(self.attn_conv.residual_tensors()?);
        uvb.pp("mlp_sconv")
            .extend(self.mlp_conv.residual_tensors()?);
        if let Some(gates) = &self.gates {
            let uvb = uvb.pp("controllers");
            for (name, gate) in [
                ("attn", &gates.q),
                ("k", &gates.k),
                ("v", &gates.v),
                ("mlp", &gates.mlp),
            ] {
                uvb.pp(name).extend(gate.residual_tensors()?);
            }
        }
        Ok(uvb.to_safetensors())
    }

    fn conv_channels(&self) -> [usize; CONVS_PER_VISIT] {
        [
            self.attn.kv_dim(),
            self.attn.kv_dim(),
            self.attn_conv.channels,
            self.mlp_conv.channels,
        ]
    }

    // Query, key and value inputs of the attention, normalized and in the model dtype.
    fn attention_streams(
        &self,
        xs: &Tensor,
        state: &LayerState<'_>,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let gating = self.gates.as_ref().zip(state.messages);
        let mixed = self
            .attention_input
            .as_ref()
            .map(|input| input.forward(state.normed_blocks, xs))
            .transpose()?;
        let stream = |index: usize| match &mixed {
            Some(mixed) => mixed.narrow(2, index, 1)?.squeeze(2),
            None => xs.to_dtype(DType::F32),
        };
        let (q, k, v) = match (&self.input_norms, gating) {
            (InputNorms::Shared(norm), None) => {
                let normed = norm.forward(&stream(0)?)?.to_dtype(self.dtype)?;
                return Ok((normed.clone(), normed.clone(), normed));
            }
            (InputNorms::Shared(norm), Some((gates, messages))) => {
                let hidden = stream(0)?;
                let normed = gates.normalize(&hidden)?;
                let gated = |gate: &MessageGate, index: usize| {
                    norm.forward(&gate.forward(&hidden, &normed, &messages.stream(index)?)?)
                };
                (
                    gated(&gates.q, MESSAGE_QUERY)?,
                    gated(&gates.k, MESSAGE_KEY)?,
                    gated(&gates.v, MESSAGE_VALUE)?,
                )
            }
            (InputNorms::PerStream { q, k, v }, None) => (
                q.forward(&stream(MESSAGE_QUERY)?)?,
                k.forward(&stream(MESSAGE_KEY)?)?,
                v.forward(&stream(MESSAGE_VALUE)?)?,
            ),
            (InputNorms::PerStream { q, k, v }, Some((gates, messages))) => {
                let gated = |norm: &Norm, gate: &MessageGate, index: usize| {
                    let hidden = stream(index)?;
                    let normed = gates.normalize(&hidden)?;
                    norm.forward(&gate.forward(&hidden, &normed, &messages.stream(index)?)?)
                };
                (
                    gated(q, &gates.q, MESSAGE_QUERY)?,
                    gated(k, &gates.k, MESSAGE_KEY)?,
                    gated(v, &gates.v, MESSAGE_VALUE)?,
                )
            }
        };
        Ok((
            q.to_dtype(self.dtype)?,
            k.to_dtype(self.dtype)?,
            v.to_dtype(self.dtype)?,
        ))
    }

    fn forward(&self, xs: &Tensor, state: LayerState<'_>) -> Result<Tensor> {
        let (q, k, v) = self.attention_streams(xs, &state)?;
        let attended = self.attn.forward(
            AttentionInputs {
                query: &q,
                key: &k,
                value: &v,
            },
            state.kv,
            &mut state.conv_states[..2],
            state.scratch,
        )?;
        let attended = self
            .attn_conv
            .forward(&attended, &attended, &mut state.conv_states[2])?;

        // A block boundary starts a new residual block: the layer input becomes a block source instead.
        let boundary_block;
        let (residual, normed_blocks) = if self.is_block_boundary {
            boundary_block = [
                state.normed_blocks,
                &[unweighted_rms_norm(xs, &self.ones, BLOCK_RESIDUAL_EPS)?],
            ]
            .concat();
            (attended, boundary_block.as_slice())
        } else {
            ((xs.to_dtype(DType::F32)? + attended)?, state.normed_blocks)
        };

        let hidden = {
            let mut hidden = self.mlp_input.single(normed_blocks, &residual)?;
            if let (Some(gates), Some(messages)) = (&self.gates, state.messages) {
                let normed = gates.normalize(&hidden)?;
                hidden = gates
                    .mlp
                    .forward(&hidden, &normed, &messages.stream(MESSAGE_MLP)?)?;
            }
            self.mlp_norm.forward(&hidden)?.to_dtype(self.dtype)?
        };
        let mlp_out = self.mlp.forward(&hidden)?;
        let mlp_out = self
            .mlp_conv
            .forward(&mlp_out, &mlp_out, &mut state.conv_states[3])?;
        (residual + mlp_out)?.to_dtype(self.dtype)
    }
}

// Short convolution inputs of one layer visit during a multi-row decode: [batch, kernel - 1 + rows, channels].
#[derive(Clone)]
struct ConvHistory {
    conv_index: usize,
    packed: Tensor,
}

// What one forward leaves for the drafter and for rewinding rejected rows; all tensors are batch-first.
#[derive(Clone, Default)]
pub(super) struct DrafterDecodeState {
    // One [batch, rows, hidden] tensor per tap visit plus the final normed state, for the rows with logits.
    taps: Vec<Tensor>,
    // Empty unless the forward decoded several rows.
    histories: Vec<ConvHistory>,
}

impl SpeculativeGraphState for DrafterDecodeState {
    fn tensors(&self) -> Vec<Tensor> {
        self.taps
            .iter()
            .chain(self.histories.iter().map(|history| &history.packed))
            .cloned()
            .collect()
    }

    fn with_tensors(&self, tensors: Vec<Tensor>) -> Result<Box<dyn SpeculativeGraphState>> {
        if tensors.len() != self.taps.len() + self.histories.len() {
            candle_core::bail!("Inkling2 drafter graph state tensor list has the wrong length");
        }
        let mut state = self.clone();
        let mut tensors = tensors.into_iter();
        for (slot, tensor) in state
            .taps
            .iter_mut()
            .chain(
                state
                    .histories
                    .iter_mut()
                    .map(|history| &mut history.packed),
            )
            .zip(&mut tensors)
        {
            *slot = tensor;
        }
        Ok(Box::new(state))
    }

    fn for_real_batch(&self, real_batch: usize) -> Result<Box<dyn SpeculativeGraphState>> {
        let mut state = self.clone();
        for tensor in state.taps.iter_mut().chain(
            state
                .histories
                .iter_mut()
                .map(|history| &mut history.packed),
        ) {
            *tensor = narrow_spec_graph_tensor(tensor, 0, tensor.dim(0)?, real_batch, "drafter")?;
        }
        Ok(Box::new(state))
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[derive(Default)]
struct DrafterTaps {
    // Layer visits whose input residual stream the drafter reads; empty while no drafter is attached.
    visits: Vec<usize>,
    // One [batch, rows, hidden] tensor per tap visit plus the final normed state, for every prompt row.
    prefill: Option<Vec<Tensor>>,
    decode: Option<DrafterDecodeState>,
}

pub struct TextModel {
    embed: Tensor,
    embed_norm: Norm,
    layers: Vec<DecoderLayer>,
    visits: Vec<LayerVisit>,
    // [loop layers, 4, hidden]
    message_queries: Option<Tensor>,
    ones: Tensor,
    rms_norm_eps: f64,
    final_input: BlockResidual,
    norm: Norm,
    lm_head: Arc<dyn QuantMethod>,
    logit_softcap: f32,
    unpadded_vocab_size: usize,
    loop_range: std::ops::Range<usize>,
    log_scaling_alpha: f64,
    log_scaling_n_floor: usize,
    kernel: usize,
    cache: EitherCache,
    device: Device,
    mapper: Box<dyn DeviceMapper + Send + Sync>,
    cfg: ModelConfigMetadata,
    max_seq_len: usize,
    dtype: DType,
    drafter_taps: Mutex<DrafterTaps>,
}

fn kv_cache_index(cache_slot: usize) -> usize {
    2 * cache_slot
}

fn conv_cache_index(cache_slot: usize) -> usize {
    2 * cache_slot + 1
}

impl TextModel {
    pub fn new(
        cfg: &TextConfig,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        paged: bool,
    ) -> Result<Self> {
        cfg.validate()?;
        let mapper = normal_loading_metadata.mapper;
        let dtype = vb.dtype();
        let hidden = cfg.hidden_size;

        let vb_nm = mapper.set_nm_device(vb.clone(), false);
        let embed = vb_nm.pp("embed").get((cfg.vocab_size, hidden), "weight")?;
        let embed_norm = Norm::new(hidden, cfg.rms_norm_eps, vb_nm.pp("embed_norm"))?;
        let norm = Norm::new(hidden, cfg.rms_norm_eps, vb_nm.pp("norm"))?;
        let lm_head =
            mistralrs_quant::linear_no_bias(hidden, cfg.vocab_size, &None, vb_nm.pp("unembed"))?;
        let final_input = BlockResidual::new(vb_nm.pp("attn_res").get_with_hints_dtype(
            hidden,
            "output_query",
            Default::default(),
            DType::F32,
        )?)?;

        let core = cfg.loop_range();
        let message_queries = if core.is_empty() || cfg.num_passes() == 1 {
            None
        } else {
            let load = |name: &str| {
                vb_nm
                    .get_with_hints_dtype(
                        (2 * core.len(), hidden),
                        name,
                        Default::default(),
                        DType::F32,
                    )?
                    .reshape((core.len(), 2, hidden))
            };
            // Stored as [query, mlp] and [key, value] pairs per loop layer.
            let query_mlp = load("middle_cycle_cross_pass_queries")?;
            let key_value = load("middle_cycle_cross_pass_kv_queries")?;
            Some(Tensor::cat(
                &[
                    query_mlp.narrow(1, 0, 1)?,
                    key_value,
                    query_mlp.narrow(1, 1, 1)?,
                ],
                1,
            )?)
        };

        let vb_layers = vb.pp("layers");
        let vb_queries = vb.pp("attn_res");
        let layers = NiceProgressBar::<_, 'b'>(
            0..cfg.num_hidden_layers,
            "Loading repeating layers",
            &normal_loading_metadata.multi_progress,
        )
        .par_iter_if_isq(|layer_idx| {
            DecoderLayer::new(
                cfg,
                layer_idx,
                mapper.set_device(layer_idx, vb_layers.pp(layer_idx), false),
                &mapper.set_device(layer_idx, vb_queries.clone(), false),
                paged,
            )
        })?;

        let visits = cfg.visits();
        let mut slot_layers = vec![0; visits.len()];
        for visit in &visits {
            slot_layers[visit.cache_slot] = visit.layer;
        }
        let mut layer_types = Vec::with_capacity(2 * visits.len());
        let mut layer_devices = Vec::with_capacity(2 * visits.len());
        for &layer in &slot_layers {
            let device = mapper
                .device_for(layer, false)
                .unwrap_or(&normal_loading_metadata.real_device)
                .clone();
            layer_types.extend([HybridLayerType::Attention, HybridLayerType::Recurrent]);
            layer_devices.extend([device.clone(), device]);
        }
        let conv_dim = layers[0].conv_channels().iter().sum();
        if layers
            .iter()
            .any(|layer| layer.conv_channels().iter().sum::<usize>() != conv_dim)
        {
            candle_core::bail!("Inkling2 layers must share one short convolution state layout");
        }
        let mut cache = HybridCache::new(
            HybridCacheConfig {
                layer_types,
                max_seq_len: cfg.max_position_embeddings,
                recurrent: RecurrentLayerConfig {
                    conv_dim,
                    conv_width: cfg.sconv_kernel_size - 1,
                    state: RecurrentStateSpec::Opaque { dims: Vec::new() },
                    recurrent_dtype: None,
                },
            },
            DType::F32,
            &layer_devices,
        )?;
        for (slot, &layer) in slot_layers.iter().enumerate() {
            if cfg.is_sliding(layer) {
                cache.caches[kv_cache_index(slot)] = HybridLayerCache::Attention(
                    KvCache::new_rotating(2, cfg.sliding_window_size, HybridCache::CACHE_GROW_SIZE),
                );
            }
        }

        Ok(Self {
            embed,
            embed_norm,
            layers,
            visits,
            message_queries,
            ones: unit_weight(hidden, &normal_loading_metadata.real_device)?,
            rms_norm_eps: cfg.rms_norm_eps,
            final_input,
            norm,
            lm_head,
            logit_softcap: cfg.final_logit_softcapping as f32,
            unpadded_vocab_size: cfg.unpadded_vocab_size,
            loop_range: core,
            log_scaling_alpha: cfg.log_scaling_alpha,
            log_scaling_n_floor: cfg.log_scaling_n_floor(),
            kernel: cfg.sconv_kernel_size,
            cache: EitherCache::Hybrid(Arc::new(Mutex::new(cache))),
            device: normal_loading_metadata.real_device,
            cfg: ModelConfigMetadata {
                max_seq_len: cfg.max_position_embeddings,
                num_layers: cfg.num_hidden_layers,
                hidden_size: hidden,
                num_kv_heads: cfg.num_key_value_heads,
                num_attn_heads: cfg.num_attention_heads,
                sliding_window: None,
                k_head_dim: cfg.head_dim,
                v_head_dim: cfg.head_dim,
                kv_cache_layout: crate::paged_attention::KvCacheLayout::Standard,
            },
            mapper,
            max_seq_len: cfg.max_position_embeddings,
            dtype,
            drafter_taps: Mutex::new(DrafterTaps::default()),
        })
    }

    fn try_residual_tensors(&self) -> Result<Vec<(String, Tensor)>> {
        let uvb = UnVarBuilder::new();
        uvb.pp("embed").add_tensor("weight", self.embed.clone());
        uvb.pp("embed_norm")
            .add_tensor("weight", self.embed_norm.weight.clone());
        uvb.pp("norm")
            .add_tensor("weight", self.norm.weight.clone());
        if let Some((unembed, _)) = self.lm_head.unquant_weight_bias() {
            uvb.pp("unembed").add_tensor("weight", unembed);
        }
        let uvb_queries = uvb.pp("attn_res");
        uvb_queries.add_tensor("output_query", self.final_input.query.squeeze(0)?);
        for (idx, layer) in self.layers.iter().enumerate() {
            if let Some(input) = &layer.attention_input {
                let query = match input.query.dim(0)? {
                    1 => input.query.squeeze(0)?,
                    _ => input.query.clone(),
                };
                uvb_queries.pp("attn_queries").add_tensor(idx - 1, query);
            }
            uvb_queries
                .pp("mlp_queries")
                .add_tensor(idx, layer.mlp_input.query.squeeze(0)?);
            uvb.pp("layers").pp(idx).extend(layer.residual_tensors()?);
        }
        if let Some(queries) = &self.message_queries {
            let pair = |first: usize, second: usize| {
                Tensor::cat(
                    &[queries.narrow(1, first, 1)?, queries.narrow(1, second, 1)?],
                    1,
                )?
                .flatten(0, 1)
            };
            uvb.add_tensor(
                "middle_cycle_cross_pass_queries",
                pair(MESSAGE_QUERY, MESSAGE_MLP)?,
            );
            uvb.add_tensor(
                "middle_cycle_cross_pass_kv_queries",
                pair(MESSAGE_KEY, MESSAGE_VALUE)?,
            );
        }
        Ok(uvb.to_safetensors())
    }

    pub fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        self.try_residual_tensors()
            .expect("Inkling2 residual tensors are plain host-visible weights")
    }

    pub fn embed(&self, input_ids: &Tensor) -> Result<Tensor> {
        let (batch, seq_len) = input_ids.dims2()?;
        let embeds = self
            .embed
            .index_select(&input_ids.flatten_all()?, 0)?
            .reshape((batch, seq_len, ()))?;
        self.embed_norm.forward(&embeds)?.to_dtype(self.dtype)
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub(super) fn dtype(&self) -> DType {
        self.dtype
    }

    pub(super) fn lm_head(&self) -> &Arc<dyn QuantMethod> {
        &self.lm_head
    }

    pub(super) fn unpadded_vocab_size(&self) -> usize {
        self.unpadded_vocab_size
    }

    pub(super) fn num_visits(&self) -> usize {
        self.visits.len()
    }

    pub(super) fn set_drafter_tap_visits(&self, visits: Vec<usize>) {
        *self.drafter_taps.lock().expect("drafter taps poisoned") = DrafterTaps {
            visits,
            ..Default::default()
        };
    }

    pub(super) fn prefill_taps(&self) -> Option<Vec<Tensor>> {
        self.drafter_taps
            .lock()
            .expect("drafter taps poisoned")
            .prefill
            .take()
    }

    pub(super) fn decode_taps(&self) -> Option<Vec<Tensor>> {
        self.drafter_taps
            .lock()
            .expect("drafter taps poisoned")
            .decode
            .as_ref()
            .map(|state| state.taps.clone())
    }

    // Detaches everything the last forward left so a graph capture frees nothing allocated outside it.
    pub(super) fn take_drafter_state(&self) -> Option<DrafterDecodeState> {
        let mut taps = self.drafter_taps.lock().expect("drafter taps poisoned");
        if taps.visits.is_empty() {
            return None;
        }
        taps.prefill = None;
        Some(taps.decode.take().unwrap_or_default())
    }

    pub(super) fn install_drafter_state(&self, state: &DrafterDecodeState) {
        self.drafter_taps
            .lock()
            .expect("drafter taps poisoned")
            .decode = Some(state.clone());
    }

    // Rewinds the short convolution states of the last multi-row decode to the rows verification kept.
    pub(super) fn rollback_rejected_rows(&self, rows: &[SpeculativeCommitRow]) -> Result<()> {
        let histories = self
            .drafter_taps
            .lock()
            .expect("drafter taps poisoned")
            .decode
            .as_mut()
            .map(|state| std::mem::take(&mut state.histories))
            .unwrap_or_default();
        if rows.iter().all(|row| row.accepted_all) {
            return Ok(());
        }
        let mut hybrid_cache = self.cache.hybrid();
        for history in &histories {
            let (batch, context, _) = history.packed.dims3()?;
            let mut keep = vec![context + 1 - self.kernel; batch];
            for row in rows {
                keep[row.batch_idx] = row.keep_rows;
            }
            // A padded graph batch keeps its pad slots behind the live rows.
            let indices = hybrid_cache
                .state_indices_for_layer(history.conv_index)?
                .ok_or_else(|| {
                    candle_core::Error::msg("Inkling2 is missing recurrent state indices")
                })?
                .narrow(0, 0, batch)?;
            let host_indices = hybrid_cache
                .state_indices_host()
                .map(|indices| indices[..batch].to_vec());
            let states = keep
                .iter()
                .enumerate()
                .map(|(batch_idx, &keep_rows)| {
                    history
                        .packed
                        .narrow(0, batch_idx, 1)?
                        .narrow(1, keep_rows, self.kernel - 1)
                })
                .collect::<Result<Vec<_>>>()?;
            let Some(HybridLayerCache::Recurrent(pool)) = hybrid_cache.get_mut(history.conv_index)
            else {
                candle_core::bail!(
                    "Inkling2 cache slot {} is not a conv state pool",
                    history.conv_index
                );
            };
            pool.scatter_conv_state_with_host_indices(
                &indices,
                host_indices.as_deref(),
                &Tensor::cat(&states, 0)?.transpose(1, 2)?.contiguous()?,
            )?;
        }
        Ok(())
    }

    pub fn cache(&self) -> &EitherCache {
        &self.cache
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn config(&self) -> &ModelConfigMetadata {
        &self.cfg
    }

    #[cfg(feature = "cuda")]
    pub fn supports_decode_graphs(&self) -> bool {
        self.layers
            .iter()
            .all(|layer| layer.attn.paged_attn.is_some())
    }

    fn log_scale(
        &self,
        ctx: &mut ModelForwardContext<'_>,
        batch: usize,
        seq_len: usize,
        decode: bool,
        device: &Device,
    ) -> Result<Option<Tensor>> {
        let last = ctx.seqlen_offsets().iter().max().copied().unwrap_or(0) + seq_len;
        // decode keeps the op so a captured graph does not freeze this host-side choice
        if !decode && last <= self.log_scaling_n_floor {
            return Ok(None);
        }
        let positions = ctx
            .text_positions(device, seq_len)?
            .ok_or_else(|| candle_core::Error::msg("Inkling2 requires token positions"))?
            .to_dtype(DType::F32)?
            .reshape((batch, seq_len, 1, 1))?;
        let ratio = ((positions + 1.0)? / self.log_scaling_n_floor as f64)?.maximum(1f32)?;
        Ok(Some(ratio.log()?.affine(self.log_scaling_alpha, 1.0)?))
    }

    // Messages for one loop layer, read from the previous pass: [batch, seq, 4, hidden].
    fn messages(
        &self,
        loop_layer: usize,
        normed_blocks: &[Tensor],
        previous_hidden: &Tensor,
    ) -> Result<Option<Messages>> {
        let Some(queries) = &self.message_queries else {
            return Ok(None);
        };
        let residual = BlockResidual {
            query: queries
                .get(loop_layer)?
                .to_device(previous_hidden.device())?,
            ones: self.ones.clone(),
        };
        let raw = residual.forward(normed_blocks, previous_hidden)?;
        let normed = unweighted_rms_norm(&raw, &self.ones, self.rms_norm_eps)?;
        Ok(Some(Messages { raw, normed }))
    }

    pub fn forward_embeds(
        &self,
        input_embeds: Tensor,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let (batch, seq_len, _) = input_embeds.dims3()?;
        let recurrent_metadata = ctx
            .recurrent_metadata()
            .cloned()
            .ok_or_else(|| candle_core::Error::msg("Inkling2 requires recurrent state metadata"))?;
        let decode = recurrent_metadata.batch_kind() != RecurrentBatchKind::Prefill;
        let kv_lens = match ctx
            .paged_input_metadata()
            .and_then(|metadata| metadata.full_paged_context_lens_cpu.clone())
        {
            Some(lens) if lens.len() == batch => lens,
            _ => (0..batch)
                .map(|row| ctx.seqlen_offsets().get(row).copied().unwrap_or(0) + seq_len)
                .collect(),
        };
        let mut scratch = ForwardScratch {
            log_scale: self.log_scale(ctx, batch, seq_len, decode, input_embeds.device())?,
            prefill_plans: HashMap::new(),
        };
        let tap_visits = self
            .drafter_taps
            .lock()
            .expect("drafter taps poisoned")
            .visits
            .clone();
        let mut taps = Vec::with_capacity(tap_visits.len() + 1);
        let mut conv_histories = (!tap_visits.is_empty() && decode && seq_len > 1).then(Vec::new);
        let mut hybrid_cache = self.cache.hybrid();

        let mut xs = input_embeds;
        // Normalized block sources; passes after the first rewind to the pre-loop prefix.
        let mut normed_blocks: Vec<Tensor> = Vec::new();
        let mut pre_loop: Option<(Tensor, usize)> = None;
        // Sources the next pass reads its messages from.
        let mut previous_pass: Option<(Vec<Tensor>, Tensor)> = None;

        for (visit_idx, visit) in self.visits.iter().enumerate() {
            let layer = &self.layers[visit.layer];
            if visit.layer == self.loop_range.start {
                match &pre_loop {
                    None => pre_loop = Some((xs.clone(), normed_blocks.len())),
                    Some((hidden, blocks)) => {
                        // Skip the block the previous pass opened with: it is the shared pre-loop state.
                        previous_pass = Some((normed_blocks[blocks + 1..].to_vec(), xs.clone()));
                        xs = hidden.clone();
                        normed_blocks.truncate(*blocks);
                    }
                }
            }
            if tap_visits.contains(&visit_idx) {
                taps.push(xs.to_device(&self.device)?);
            }
            xs = self.mapper.map(xs, visit.layer)?;
            let messages = match (&previous_pass, visit.pass) {
                (Some((blocks, hidden)), pass) if pass > 0 => {
                    self.messages(visit.layer - self.loop_range.start, blocks, hidden)?
                }
                _ => None,
            };

            let conv_index = conv_cache_index(visit.cache_slot);
            let indices = hybrid_cache
                .state_indices_for_layer(conv_index)?
                .ok_or_else(|| {
                    candle_core::Error::msg("Inkling2 is missing recurrent state indices")
                })?;
            let paged = ctx.paged_layer(visit.cache_slot);
            let fresh = !decode
                && match &paged {
                    Some(_) => kv_lens.iter().all(|&len| len == seq_len),
                    None => hybrid_cache
                        .get(kv_cache_index(visit.cache_slot))
                        .and_then(HybridLayerCache::as_kv_cache)
                        .is_none_or(|kv| kv.current_seq_len() == 0),
                };
            let channels = layer.conv_channels();
            let Some(HybridLayerCache::Recurrent(pool)) = hybrid_cache.get_mut(conv_index) else {
                candle_core::bail!("Inkling2 cache slot {conv_index} is not a conv state pool");
            };
            // The pool stores [batch, channels, kernel - 1]; convolutions read [batch, kernel - 1, channels].
            let packed = if fresh {
                Tensor::zeros(
                    (batch, self.kernel - 1, channels.iter().sum::<usize>()),
                    DType::F32,
                    xs.device(),
                )?
            } else {
                pool.gather_conv_state(&indices)?.transpose(1, 2)?
            };
            let mut conv_states = Vec::with_capacity(CONVS_PER_VISIT);
            let mut offset = 0;
            for width in channels {
                conv_states.push(packed.narrow(2, offset, width)?);
                offset += width;
            }

            let kv = match paged {
                Some(((key_cache, value_cache), metadata)) => VisitKv::Paged(PagedKv {
                    key_cache,
                    value_cache,
                    metadata,
                    kv_lens: &kv_lens,
                    decode,
                }),
                None => {
                    let Some(HybridLayerCache::Attention(kv_cache)) =
                        hybrid_cache.get_mut(kv_cache_index(visit.cache_slot))
                    else {
                        candle_core::bail!(
                            "Inkling2 cache slot {} is not attention",
                            visit.cache_slot
                        );
                    };
                    VisitKv::Eager(kv_cache)
                }
            };
            let out = layer.forward(
                &xs,
                LayerState {
                    normed_blocks: &normed_blocks,
                    messages: messages.as_ref(),
                    kv,
                    conv_states: &mut conv_states,
                    scratch: &mut scratch,
                },
            )?;

            let Some(HybridLayerCache::Recurrent(pool)) = hybrid_cache.get_mut(conv_index) else {
                candle_core::bail!("Inkling2 cache slot {conv_index} is not a conv state pool");
            };
            let advanced = conv_states
                .iter()
                .map(|state| state.narrow(1, seq_len, self.kernel - 1))
                .collect::<Result<Vec<_>>>()?;
            pool.scatter_conv_state_with_host_indices(
                &indices,
                recurrent_metadata.state_indices_host(),
                &Tensor::cat(&advanced, 2)?.transpose(1, 2)?.contiguous()?,
            )?;
            if let Some(histories) = &mut conv_histories {
                histories.push(ConvHistory {
                    conv_index,
                    packed: Tensor::cat(&conv_states, 2)?,
                });
            }

            if layer.is_block_boundary {
                normed_blocks.push(unweighted_rms_norm(&xs, &self.ones, BLOCK_RESIDUAL_EPS)?);
            }
            xs = out;
        }

        let xs = xs.to_device(&self.device)?;
        let xs = self.final_input.single(&normed_blocks, &xs)?;
        let xs = self.norm.forward(&xs)?.to_dtype(self.dtype)?;
        if !tap_visits.is_empty() {
            taps.push(xs.clone());
            let decode_taps = taps
                .iter()
                .map(|tap| ctx.logits(tap))
                .collect::<Result<Vec<_>>>()?;
            let mut state = self.drafter_taps.lock().expect("drafter taps poisoned");
            state.prefill = (!decode).then_some(taps);
            state.decode = Some(DrafterDecodeState {
                taps: decode_taps,
                histories: conv_histories.unwrap_or_default(),
            });
        }
        let xs = ctx.logits(&xs)?;
        let logits = ctx.lm_head(&*self.lm_head, &xs)?;
        // The unembedding is stored padded to `vocab_size`.
        let logits = if ctx.needs_logits() {
            logits.narrow(D::Minus1, 0, self.unpadded_vocab_size)?
        } else {
            logits
        };
        mistralrs_quant::softcap(&logits, self.logit_softcap)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CHANNELS: usize = 8;
    const INPUT: usize = 6;
    const HEADS: usize = 2;
    const KERNEL: usize = 4;
    const ROWS: usize = 7;
    const TOLERANCE: f32 = 1e-5;

    fn random(shape: &[usize]) -> Tensor {
        Tensor::randn(0f32, 1f32, shape, &Device::Cpu).unwrap()
    }

    fn static_conv() -> ShortConv {
        let weight = random(&[KERNEL, CHANNELS]);
        let scale = ((KERNEL + 1) as f64).sqrt();
        ShortConv {
            taps: fold_taps(&weight, scale).unwrap(),
            lag_order: lag_order(KERNEL, &Device::Cpu).unwrap(),
            kind: ShortConvKind::Static(weight),
            scale,
            channels: CHANNELS,
            kernel: KERNEL,
        }
    }

    fn dynamic_conv() -> ShortConv {
        let static_weight = random(&[KERNEL, CHANNELS]);
        let scale = ((2 * KERNEL + 1) as f64).sqrt();
        let lag_order = lag_order(KERNEL, &Device::Cpu).unwrap();
        ShortConv {
            taps: fold_taps(&static_weight.index_select(&lag_order, 0).unwrap(), scale).unwrap(),
            lag_order,
            scale,
            kind: ShortConvKind::Dynamic {
                static_weight,
                weight_proj: Arc::new(
                    UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(
                        random(&[HEADS * KERNEL, INPUT]),
                        None,
                    )))
                    .unwrap(),
                ),
                heads: HEADS,
            },
            channels: CHANNELS,
            kernel: KERNEL,
        }
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
        (a - b)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap()
    }

    // Rewinding a multi-row forward to a kept prefix must leave the state a forward of only that prefix leaves.
    #[test]
    fn conv_history_rewinds_to_any_kept_prefix() {
        for conv in [static_conv(), dynamic_conv()] {
            let xs = random(&[1, ROWS, CHANNELS]);
            let dynamic_input = random(&[1, ROWS, INPUT]);
            let initial = random(&[1, KERNEL - 1, CHANNELS]);
            let mut history = initial.clone();
            let full = conv.forward(&xs, &dynamic_input, &mut history).unwrap();
            assert_eq!(history.dims(), [1, KERNEL - 1 + ROWS, CHANNELS]);
            for keep in 1..ROWS {
                let mut prefix = initial.clone();
                let kept = conv
                    .forward(
                        &xs.narrow(1, 0, keep).unwrap(),
                        &dynamic_input.narrow(1, 0, keep).unwrap(),
                        &mut prefix,
                    )
                    .unwrap();
                assert!(max_abs_diff(&kept, &full.narrow(1, 0, keep).unwrap()) < TOLERANCE);
                let rewound = history.narrow(1, keep, KERNEL - 1).unwrap();
                let advanced = prefix.narrow(1, keep, KERNEL - 1).unwrap();
                assert!(max_abs_diff(&rewound, &advanced) < TOLERANCE);

                let mut resumed = rewound;
                let next = conv
                    .forward(
                        &xs.narrow(1, keep, 1).unwrap(),
                        &dynamic_input.narrow(1, keep, 1).unwrap(),
                        &mut resumed,
                    )
                    .unwrap();
                assert!(max_abs_diff(&next, &full.narrow(1, keep, 1).unwrap()) < TOLERANCE);
            }
        }
    }

    const EXPERTS: usize = 3;
    const MID: usize = 3;
    const TOPK: usize = 2;
    const LORA_RANK: usize = 2;
    const LORA_ALPHA: f64 = 4.0;
    const LORA_SCALE: f64 = 2.0;
    const LORA_TOLERANCE: f32 = 1e-3;
    const LORA_SLOT: mistralrs_quant::LoraSlotId = 1;
    const EXPERTS_PATH: [&str; 6] = ["model", "llm", "layers", "0", "mlp", "experts"];
    const ADAPTER_EXPERTS: &str = "base_model.model.model.language_model.layers.0.mlp.experts";
    const ARCHITECTURE: &str = r#"{"architectures":["Inkling2ForConditionalGeneration"]}"#;

    struct ExpertLoraCase {
        experts: Experts,
        execution: Arc<mistralrs_quant::LoraExecution>,
        // transformers layout, merged with the adapter the way PEFT merges it
        merged_gate_up: Tensor,
        merged_down: Tensor,
    }

    // PEFT ParamWrapper keeps A expert-major and B rank-major: delta = einsum("o r e, e r i -> e o i").
    fn peft_delta(a: &Tensor, b: &Tensor) -> Tensor {
        let (outputs, inputs) = (b.dim(0).unwrap(), a.dim(1).unwrap());
        let a = a.reshape((EXPERTS, LORA_RANK, inputs)).unwrap();
        let b = b
            .reshape((outputs, LORA_RANK, EXPERTS))
            .unwrap()
            .permute((2, 0, 1))
            .unwrap()
            .contiguous()
            .unwrap();
        (b.matmul(&a).unwrap() * LORA_SCALE).unwrap()
    }

    fn expert_lora_case(split: bool, zero_b: bool) -> ExpertLoraCase {
        use crate::pipeline::{AutoMultimodalLoader, MultimodalModelLoader};
        use mistralrs_quant::ShardedSafeTensors;

        let cfg: TextConfig = serde_json::from_value(serde_json::json!({
            "hidden_size": CHANNELS,
            "num_hidden_layers": 1,
            "num_attention_heads": HEADS,
            "n_routed_experts": EXPERTS,
            "intermediate_size": MID,
            "_mistralrs_expert_gate_up_split": split,
        }))
        .unwrap();
        let gate_up = random(&[EXPERTS, 2 * MID, CHANNELS]);
        let down = random(&[EXPERTS, CHANNELS, MID]);
        let stored_gate_up = if split {
            gate_up.clone()
        } else {
            Tensor::stack(
                &[
                    gate_up.narrow(1, 0, MID).unwrap(),
                    gate_up.narrow(1, MID, MID).unwrap(),
                ],
                2,
            )
            .unwrap()
            .reshape((EXPERTS, 2 * MID, CHANNELS))
            .unwrap()
        };
        let prefix = EXPERTS_PATH.join(".");
        let checkpoint = HashMap::from([
            (format!("{prefix}.w13_weight"), stored_gate_up),
            (format!("{prefix}.w2_weight"), down.clone()),
        ]);
        let registry = Arc::new(
            AutoMultimodalLoader
                .new_lora_registry(ARCHITECTURE)
                .unwrap(),
        );
        let vb = EXPERTS_PATH.iter().fold(
            ShardedSafeTensors::wrap(checkpoint, DType::F32, Device::Cpu)
                .with_lora_registry(registry.clone()),
            |vb, part| vb.pp(part),
        );
        let experts = Experts::new(&cfg, vb).unwrap();
        registry.finalize().unwrap();

        let factor = |rows: usize, cols: usize, zero: bool| {
            if zero {
                Tensor::zeros((rows, cols), DType::F32, &Device::Cpu).unwrap()
            } else {
                random(&[rows, cols])
            }
        };
        let gate_up_a = factor(EXPERTS * LORA_RANK, CHANNELS, false);
        let gate_up_b = factor(2 * MID, EXPERTS * LORA_RANK, zero_b);
        let down_a = factor(EXPERTS * LORA_RANK, MID, false);
        let down_b = factor(CHANNELS, EXPERTS * LORA_RANK, zero_b);
        let merged_gate_up = (&gate_up + peft_delta(&gate_up_a, &gate_up_b)).unwrap();
        let merged_down = (&down + peft_delta(&down_a, &down_b)).unwrap();
        let adapter = HashMap::from([
            (
                format!("{ADAPTER_EXPERTS}.base_layer.lora_A.weight"),
                gate_up_a,
            ),
            (
                format!("{ADAPTER_EXPERTS}.base_layer.lora_B.weight"),
                gate_up_b,
            ),
            (format!("{ADAPTER_EXPERTS}.lora_A.weight"), down_a),
            (format!("{ADAPTER_EXPERTS}.lora_B.weight"), down_b),
        ]);
        let config: mistralrs_quant::LoraConfig = serde_json::from_value(serde_json::json!({
            "r": LORA_RANK,
            "lora_alpha": LORA_ALPHA,
            "target_parameters": ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
        }))
        .unwrap();
        let loaded = mistralrs_quant::load_dynamic_lora_weights(
            &registry,
            &config,
            &ShardedSafeTensors::wrap(adapter, DType::F32, Device::Cpu),
        )
        .unwrap();
        assert_eq!(loaded.experts.len(), 1);
        let mut execution =
            mistralrs_quant::LoraExecution::new(registry.runtime_id(), vec![Some(LORA_SLOT); ROWS]);
        for (site, weights) in loaded.experts {
            execution.insert_expert(&site, LORA_SLOT, weights).unwrap();
        }
        ExpertLoraCase {
            experts,
            execution: Arc::new(execution),
            merged_gate_up,
            merged_down,
        }
    }

    fn expert_routes() -> (Tensor, Tensor, Tensor) {
        let ids = (0..ROWS)
            .flat_map(|row| [row % EXPERTS, (row + 1) % EXPERTS])
            .map(|expert| u32::try_from(expert).unwrap())
            .collect::<Vec<_>>();
        (
            random(&[ROWS, CHANNELS]),
            random(&[ROWS, TOPK]),
            Tensor::from_vec(ids, (ROWS, TOPK), &Device::Cpu).unwrap(),
        )
    }

    fn dense_experts(case: &ExpertLoraCase, xs: &Tensor, weights: &Tensor, ids: &Tensor) -> Tensor {
        let ids = ids.flatten_all().unwrap();
        let xs = xs
            .unsqueeze(1)
            .unwrap()
            .broadcast_as((ROWS, TOPK, CHANNELS))
            .unwrap()
            .reshape((ROWS * TOPK, CHANNELS, 1))
            .unwrap();
        let gate_up = case
            .merged_gate_up
            .index_select(&ids, 0)
            .unwrap()
            .matmul(&xs)
            .unwrap()
            .squeeze(2)
            .unwrap();
        let activated = mistralrs_quant::softcap_swiglu(
            &gate_up,
            case.experts.gate_softcap,
            case.experts.up_softcap,
            GateUpLayout::Split,
        )
        .unwrap();
        case.merged_down
            .index_select(&ids, 0)
            .unwrap()
            .matmul(&activated.unsqueeze(2).unwrap())
            .unwrap()
            .reshape((ROWS, TOPK, CHANNELS))
            .unwrap()
            .broadcast_mul(&weights.unsqueeze(2).unwrap())
            .unwrap()
            .sum(1)
            .unwrap()
    }

    #[test]
    fn expert_lora_matches_merged_dense_weights_in_both_gate_up_layouts() {
        for split in [false, true] {
            let case = expert_lora_case(split, false);
            let (xs, weights, ids) = expert_routes();
            let base = case.experts.forward(&xs, &weights, &ids).unwrap();
            let adapted =
                mistralrs_quant::with_lora_execution(Some(case.execution.clone()), || {
                    case.experts.forward(&xs, &weights, &ids).unwrap()
                });
            let expected = dense_experts(&case, &xs, &weights, &ids);
            assert!(max_abs_diff(&base, &expected) > 0.1);
            let error = max_abs_diff(&adapted, &expected);
            assert!(error < LORA_TOLERANCE, "split={split}: max error {error}");
        }
    }

    #[test]
    fn expert_lora_with_zero_delta_reproduces_base_output_exactly() {
        for split in [false, true] {
            let case = expert_lora_case(split, true);
            let (xs, weights, ids) = expert_routes();
            let base = case.experts.forward(&xs, &weights, &ids).unwrap();
            let adapted =
                mistralrs_quant::with_lora_execution(Some(case.execution.clone()), || {
                    case.experts.forward(&xs, &weights, &ids).unwrap()
                });
            assert_eq!(
                base.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                adapted.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                "split={split}"
            );
        }
    }
}
