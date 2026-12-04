#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::{collections::HashMap, path::Path, sync::Arc};

use candle_core::{DType, Device, Result, Tensor, D};
use candle_nn::Linear;
use mistralrs_quant::{QuantMethod, QuantMethodConfig, UnquantLinear};

use super::{config::DrafterConfig, text::Norm};

const MARKOV_HEAD_TYPE: &str = "rnn_hidden";
const MIN_CONTEXT_CAPACITY: usize = 256;
// Windowed layers buffer this many windows of rows before compacting down to the newest one.
const WINDOW_CAPACITY_FACTOR: usize = 2;
// Gate, candidate and latent chunks of the recurrent head projection.
const HEAD_CHUNKS: usize = 3;

pub(super) struct DrafterTarget<'a> {
    pub lm_head: &'a Arc<dyn QuantMethod>,
    pub unpadded_vocab_size: usize,
    pub num_visits: usize,
    pub max_positions: usize,
    pub device: &'a Device,
    pub dtype: DType,
}

struct Checkpoint<'a> {
    tensors: &'a HashMap<String, Tensor>,
    device: &'a Device,
    dtype: DType,
    eps: f64,
}

impl Checkpoint<'_> {
    fn get(&self, name: &str) -> Result<Tensor> {
        self.tensors
            .get(name)
            .ok_or_else(|| {
                candle_core::Error::msg(format!("Inkling2 drafter checkpoint is missing `{name}`"))
            })?
            .to_device(self.device)
    }

    fn f32(&self, name: &str) -> Result<Tensor> {
        self.get(name)?.to_dtype(DType::F32)
    }

    fn norm(&self, name: &str) -> Result<Norm> {
        Norm::from_weight(&self.get(&format!("{name}.weight"))?, self.eps)
    }

    fn linear(&self, name: &str) -> Result<Arc<dyn QuantMethod>> {
        let weight = self.get(&format!("{name}.weight"))?.to_dtype(self.dtype)?;
        Ok(Arc::new(UnquantLinear::new(
            QuantMethodConfig::Unquantized(Linear::new(weight, None)),
        )?))
    }
}

#[derive(Clone, Copy)]
struct AttentionShape {
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
}

struct Rope {
    // [positions], the position ids themselves in f32
    positions: Tensor,
    // [1, head_dim / 2]
    inv_freq: Tensor,
}

impl Rope {
    fn new(head_dim: usize, theta: f64, positions: usize, device: &Device) -> Result<Self> {
        let half = head_dim / 2;
        let inv_freq = (0..half)
            .map(|pair| theta.powf(-((2 * pair) as f64) / head_dim as f64) as f32)
            .collect::<Vec<_>>();
        Ok(Self {
            positions: Tensor::arange(0f32, positions as f32, device)?,
            inv_freq: Tensor::from_vec(inv_freq, (1, half), device)?,
        })
    }

    // Half-split rotation of [rows, heads, head_dim] in f32; row `i` sits at position `start + i`.
    fn apply(&self, xs: &Tensor, start: usize) -> Result<Tensor> {
        let (rows, _, head_dim) = xs.dims3()?;
        let half = head_dim / 2;
        let angles = self
            .positions
            .narrow(0, start, rows)?
            .unsqueeze(1)?
            .broadcast_mul(&self.inv_freq)?
            .unsqueeze(1)?;
        let (cos, sin) = (angles.cos()?, angles.sin()?);
        let (first, second) = (xs.narrow(2, 0, half)?, xs.narrow(2, half, half)?);
        Tensor::cat(
            &[
                (first.broadcast_mul(&cos)? - second.broadcast_mul(&sin)?)?,
                (first.broadcast_mul(&sin)? + second.broadcast_mul(&cos)?)?,
            ],
            2,
        )
    }
}

// Projected target features one drafter layer attends to, in f32.
#[derive(Default)]
struct LayerContext {
    // keys and values, each [kv_heads, capacity, head_dim]
    buffers: Option<[Tensor; 2]>,
    // target position of buffer row 0
    first: usize,
    rows: usize,
}

impl LayerContext {
    fn capacity(&self) -> usize {
        self.buffers.as_ref().map_or(0, |[keys, _]| keys.dims()[1])
    }

    fn reserve(&mut self, rows: usize, limit: Option<usize>, like: &Tensor) -> Result<()> {
        let capacity = self.capacity();
        if rows <= capacity {
            return Ok(());
        }
        let grown = rows.max(2 * capacity).max(MIN_CONTEXT_CAPACITY);
        let grown = limit.map_or(grown, |limit| grown.min(limit));
        let (kv_heads, _, head_dim) = like.dims3()?;
        let grow = |index: usize| {
            let buffer = Tensor::zeros((kv_heads, grown, head_dim), DType::F32, like.device())?;
            if let Some(buffers) = self.buffers.as_ref().filter(|_| self.rows > 0) {
                buffer.slice_set(&buffers[index].narrow(1, 0, self.rows)?.contiguous()?, 1, 0)?;
            }
            Ok::<_, candle_core::Error>(buffer)
        };
        self.buffers = Some([grow(0)?, grow(1)?]);
        Ok(())
    }

    // keys and values: [kv_heads, incoming, head_dim], continuing right after the buffered rows.
    fn append(&mut self, keys: &Tensor, values: &Tensor, window: Option<usize>) -> Result<()> {
        let mut incoming = keys.dim(1)?;
        let mut sources = [keys.clone(), values.clone()];
        let limit = window.map(|window| WINDOW_CAPACITY_FACTOR * window);
        if let Some(window) = window {
            if incoming >= window {
                // older rows can never be attended again
                let skipped = incoming - window;
                for source in &mut sources {
                    *source = source.narrow(1, skipped, window)?;
                }
                self.first += self.rows + skipped;
                self.rows = 0;
                incoming = window;
            } else if self.rows + incoming > WINDOW_CAPACITY_FACTOR * window {
                let kept = self.rows.min(window);
                let dropped = self.rows - kept;
                for buffer in self.buffers.iter().flatten() {
                    let newest = buffer.narrow(1, dropped, kept)?.force_contiguous()?;
                    buffer.slice_set(&newest, 1, 0)?;
                }
                self.first += dropped;
                self.rows = kept;
            }
        }
        self.reserve(self.rows + incoming, limit, &sources[0])?;
        for (buffer, source) in self.buffers.iter().flatten().zip(&sources) {
            buffer.slice_set(&source.contiguous()?, 1, self.rows)?;
        }
        self.rows += incoming;
        Ok(())
    }

    // The live rows in storage of their own, so appends to either side never reach the other.
    fn duplicate(&self) -> Result<Self> {
        let buffers = match &self.buffers {
            Some(buffers) if self.rows > 0 => {
                let live =
                    |index: usize| buffers[index].narrow(1, 0, self.rows)?.force_contiguous();
                Some([live(0)?, live(1)?])
            }
            _ => None,
        };
        Ok(Self {
            buffers,
            first: self.first,
            rows: self.rows,
        })
    }

    fn bytes(&self) -> usize {
        self.buffers
            .iter()
            .flatten()
            .map(|buffer| buffer.elem_count() * buffer.dtype().size_in_bytes())
            .sum()
    }

    // Keys and values at target positions [start, end), each [kv_heads, end - start, head_dim].
    fn span(&self, start: usize, end: usize) -> Result<(Tensor, Tensor)> {
        let Some([keys, values]) = &self.buffers else {
            candle_core::bail!("Inkling2 drafter context is empty");
        };
        let offset = start - self.first;
        Ok((
            keys.narrow(1, offset, end - start)?,
            values.narrow(1, offset, end - start)?,
        ))
    }
}

// Everything the drafter knows about one sequence: target features of every committed row.
pub(super) struct SequenceContext {
    len: usize,
    layers: Vec<LayerContext>,
    // [1, hidden] mixed features of row `len - 1`, conditioning the recurrent head
    head_feature: Option<Tensor>,
}

impl SequenceContext {
    pub(super) fn len(&self) -> usize {
        self.len
    }

    pub(super) fn duplicate(&self) -> Result<Self> {
        Ok(Self {
            len: self.len,
            layers: self
                .layers
                .iter()
                .map(LayerContext::duplicate)
                .collect::<Result<Vec<_>>>()?,
            head_feature: self.head_feature.clone(),
        })
    }

    pub(super) fn bytes(&self) -> usize {
        self.layers.iter().map(LayerContext::bytes).sum()
    }
}

struct DrafterLayer {
    context_norm: Norm,
    input_norm: Norm,
    mlp_norm: Norm,
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    k_context: Arc<dyn QuantMethod>,
    v_context: Arc<dyn QuantMethod>,
    q_norm: Norm,
    k_norm: Norm,
    k_context_norm: Norm,
    gate_proj: Arc<dyn QuantMethod>,
    up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
    window: Option<usize>,
    shape: AttentionShape,
    dtype: DType,
}

impl DrafterLayer {
    fn new(checkpoint: &Checkpoint<'_>, index: usize, cfg: &DrafterConfig) -> Result<Self> {
        let name = |suffix: &str| format!("layers.{index}.{suffix}");
        Ok(Self {
            context_norm: checkpoint.norm(&name("dflare_norm"))?,
            input_norm: checkpoint.norm(&name("input_layernorm"))?,
            mlp_norm: checkpoint.norm(&name("post_attention_layernorm"))?,
            q_proj: checkpoint.linear(&name("self_attn.q_proj"))?,
            k_proj: checkpoint.linear(&name("self_attn.k_proj"))?,
            v_proj: checkpoint.linear(&name("self_attn.v_proj"))?,
            o_proj: checkpoint.linear(&name("self_attn.o_proj"))?,
            k_context: checkpoint.linear(&name("self_attn.k_proj_ctx"))?,
            v_context: checkpoint.linear(&name("self_attn.v_proj_ctx"))?,
            q_norm: checkpoint.norm(&name("self_attn.q_norm"))?,
            k_norm: checkpoint.norm(&name("self_attn.k_norm"))?,
            k_context_norm: checkpoint.norm(&name("self_attn.k_norm_ctx"))?,
            gate_proj: checkpoint.linear(&name("mlp.gate_proj"))?,
            up_proj: checkpoint.linear(&name("mlp.up_proj"))?,
            down_proj: checkpoint.linear(&name("mlp.down_proj"))?,
            // the anchor row sees itself plus one full window of context
            window: cfg
                .local_layer_ids
                .contains(&index)
                .then_some(cfg.sliding_window_size),
            shape: AttentionShape {
                heads: cfg.num_attention_heads,
                kv_heads: cfg.num_key_value_heads,
                head_dim: cfg.head_dim,
            },
            dtype: checkpoint.dtype,
        })
    }

    fn project(&self, proj: &Arc<dyn QuantMethod>, xs: &Tensor, heads: usize) -> Result<Tensor> {
        let rows = xs.dim(0)?;
        proj.forward(&xs.to_dtype(self.dtype)?)?
            .to_dtype(DType::F32)?
            .reshape((rows, heads, self.shape.head_dim))
    }

    // [rows, hidden] mixed target features to rotated keys and values, each [kv_heads, rows, head_dim].
    fn context(&self, mixed: &Tensor, rope: &Rope, start: usize) -> Result<(Tensor, Tensor)> {
        let features = self.context_norm.forward(mixed)?;
        let keys = self.project(&self.k_context, &features, self.shape.kv_heads)?;
        let keys = rope.apply(&self.k_context_norm.forward(&keys)?, start)?;
        let values = self.project(&self.v_context, &features, self.shape.kv_heads)?;
        Ok((keys.transpose(0, 1)?, values.transpose(0, 1)?))
    }

    // Every block row attends to the whole block and to the context the anchor at `position` may see.
    fn attend(
        &self,
        xs: &Tensor,
        context: &LayerContext,
        rope: &Rope,
        position: usize,
    ) -> Result<Tensor> {
        let AttentionShape {
            heads,
            kv_heads,
            head_dim,
        } = self.shape;
        let rows = xs.dim(0)?;
        let group = heads / kv_heads;
        let q = rope.apply(
            &self
                .q_norm
                .forward(&self.project(&self.q_proj, xs, heads)?)?,
            position,
        )?;
        let k = rope.apply(
            &self
                .k_norm
                .forward(&self.project(&self.k_proj, xs, kv_heads)?)?,
            position,
        )?;
        let v = self.project(&self.v_proj, xs, kv_heads)?;
        let q = q
            .reshape((rows, kv_heads, group, head_dim))?
            .permute((1, 2, 0, 3))?
            .reshape((kv_heads, group * rows, head_dim))?;
        let (k, v) = (
            k.transpose(0, 1)?.contiguous()?,
            v.transpose(0, 1)?.contiguous()?,
        );
        let start = self
            .window
            .map_or(0, |window| position.saturating_sub(window));
        let (context_k, context_v) = context.span(start.max(context.first), position)?;

        let scale = (head_dim as f64).powf(-0.5);
        let context_logits = (q.matmul(&context_k.transpose(1, 2)?)? * scale)?;
        let block_logits = (q.matmul(&k.transpose(1, 2)?)? * scale)?;
        let max = context_logits
            .max_keepdim(D::Minus1)?
            .maximum(&block_logits.max_keepdim(D::Minus1)?)?;
        let context_weights = context_logits.broadcast_sub(&max)?.exp()?;
        let block_weights = block_logits.broadcast_sub(&max)?.exp()?;
        let total =
            (context_weights.sum_keepdim(D::Minus1)? + block_weights.sum_keepdim(D::Minus1)?)?;
        let mixed = (context_weights.matmul(&context_v)? + block_weights.matmul(&v)?)?
            .broadcast_div(&total)?
            .reshape((kv_heads, group, rows, head_dim))?
            .permute((2, 0, 1, 3))?
            .reshape((rows, heads * head_dim))?;
        self.o_proj
            .forward(&mixed.to_dtype(self.dtype)?)?
            .to_dtype(DType::F32)
    }

    // xs: [rows, hidden] residual stream in f32.
    fn forward(
        &self,
        xs: &Tensor,
        context: &LayerContext,
        rope: &Rope,
        position: usize,
    ) -> Result<Tensor> {
        let attended = self.attend(&self.input_norm.forward(xs)?, context, rope, position)?;
        let xs = (xs + attended)?;
        let hidden = self.mlp_norm.forward(&xs)?.to_dtype(self.dtype)?;
        let gated = (self.gate_proj.forward(&hidden)?.silu()? * self.up_proj.forward(&hidden)?)?;
        xs + self.down_proj.forward(&gated)?.to_dtype(DType::F32)?
    }
}

// Recurrent head: each draft row conditions on the previous draft token through a small state.
struct MarkovHead {
    context_norm: Norm,
    // [vocab, rank]
    token_embed: Tensor,
    // [2 * rank, 3 * rank], rows for the state then the previous token embedding
    recurrent: Tensor,
    // [2 * hidden, 3 * rank], rows for the block hidden state then the target features
    fixed: Tensor,
    // [1, 3 * rank]
    bias: Tensor,
    // latent [.., rank] to logits [.., vocab]: the target unembedding applied to the latent correction basis
    correction: Arc<dyn QuantMethod>,
    // [1, hidden]
    correction_bias: Tensor,
    rank: usize,
    vocab: usize,
    dtype: DType,
}

impl MarkovHead {
    fn new(
        checkpoint: &Checkpoint<'_>,
        cfg: &DrafterConfig,
        target: &DrafterTarget<'_>,
    ) -> Result<Self> {
        let rank = cfg.markov_rank;
        // [3 * rank, 2 * rank + 2 * hidden]
        let joint = checkpoint.f32("markov_head.rnn_proj.weight")?;
        let correction = checkpoint
            .get("markov_head.hidden_out.weight")?
            .to_dtype(target.dtype)?;
        let correction_logits = target
            .lm_head
            .forward(&correction.t()?.contiguous()?)?
            .narrow(D::Minus1, 0, target.unpadded_vocab_size)?
            .t()?
            .contiguous()?;
        Ok(Self {
            context_norm: checkpoint.norm("markov_head.dflare_norm")?,
            token_embed: checkpoint.get("markov_head.markov_w1.weight")?,
            recurrent: joint.narrow(1, 0, 2 * rank)?.t()?.contiguous()?,
            fixed: joint
                .narrow(1, 2 * rank, 2 * cfg.hidden_size)?
                .t()?
                .contiguous()?,
            bias: checkpoint
                .f32("markov_head.rnn_proj.bias")?
                .reshape((1, HEAD_CHUNKS * rank))?,
            correction: Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
                Linear::new(correction_logits, None),
            ))?),
            correction_bias: checkpoint
                .f32("markov_head.hidden_out.bias")?
                .reshape((1, cfg.hidden_size))?,
            rank,
            vocab: target.unpadded_vocab_size,
            dtype: target.dtype,
        })
    }

    // hidden [batch, rows, hidden] after each anchor row, feature [batch, hidden], anchors [batch] u32 to [batch, rows] u32.
    fn forward(
        &self,
        hidden: &Tensor,
        feature: &Tensor,
        anchors: &Tensor,
        lm_head: &Arc<dyn QuantMethod>,
    ) -> Result<Tensor> {
        let (batch, rows, width) = hidden.dims3()?;
        let base = lm_head
            .forward(
                &hidden
                    .broadcast_add(&self.correction_bias)?
                    .to_dtype(self.dtype)?,
            )?
            .narrow(D::Minus1, 0, self.vocab)?
            .to_dtype(DType::F32)?;
        let features = feature.unsqueeze(1)?.broadcast_as(hidden.shape())?;
        let fixed = Tensor::cat(&[hidden, &features], 2)?
            .reshape((batch * rows, 2 * width))?
            .matmul(&self.fixed)?
            .broadcast_add(&self.bias)?
            .reshape((batch, rows, HEAD_CHUNKS * self.rank))?;
        let mut state = Tensor::zeros((batch, self.rank), DType::F32, hidden.device())?;
        let mut previous = anchors.clone();
        let mut drafts = Vec::with_capacity(rows);
        for row in 0..rows {
            let embed = self
                .token_embed
                .index_select(&previous, 0)?
                .to_dtype(DType::F32)?;
            let joint = (fixed.narrow(1, row, 1)?.squeeze(1)?
                + Tensor::cat(&[&state, &embed], 1)?.matmul(&self.recurrent)?)?;
            let gate = candle_nn::ops::sigmoid(&joint.narrow(1, 0, self.rank)?)?;
            let candidate = joint.narrow(1, self.rank, self.rank)?.tanh()?;
            state = (&candidate + gate * (state - &candidate)?)?;
            let latent = joint.narrow(1, 2 * self.rank, self.rank)?.tanh()?;
            let correction = self
                .correction
                .forward(&latent.to_dtype(self.dtype)?)?
                .to_dtype(DType::F32)?;
            // softcapping is monotonic, so the greedy token is read off the uncapped logits
            let logits = (base.narrow(1, row, 1)?.squeeze(1)? + correction)?;
            previous = logits.argmax(D::Minus1)?;
            drafts.push(previous.clone());
        }
        Tensor::stack(&drafts, 1)
    }
}

pub(super) struct Drafter {
    layers: Vec<DrafterLayer>,
    norm: Norm,
    head: MarkovHead,
    // [layers + 1, taps], each row a softmaxed mixture over the target taps
    fuse: Tensor,
    // [block - 1, hidden]
    mask_rows: Tensor,
    rope: Rope,
    tap_visits: Vec<usize>,
    block_size: usize,
}

impl Drafter {
    pub(super) fn load(
        cfg: &DrafterConfig,
        weights: &Path,
        target: DrafterTarget<'_>,
    ) -> Result<Self> {
        let tensors = candle_core::safetensors::load(weights, target.device)?;
        Self::new(cfg, &tensors, target)
    }

    fn new(
        cfg: &DrafterConfig,
        tensors: &HashMap<String, Tensor>,
        target: DrafterTarget<'_>,
    ) -> Result<Self> {
        if cfg.markov_head_type != MARKOV_HEAD_TYPE {
            candle_core::bail!(
                "unsupported Inkling2 drafter head `{}`, expected `{MARKOV_HEAD_TYPE}`",
                cfg.markov_head_type
            );
        }
        // The last target id names the final normed state; the others are layer visits.
        let Some((&last, tap_visits)) = cfg.target_layer_ids.split_last() else {
            candle_core::bail!("Inkling2 drafter has no target layers");
        };
        if last != target.num_visits || tap_visits.iter().any(|&visit| visit >= last) {
            candle_core::bail!(
                "Inkling2 drafter targets {:?} do not fit a model with {} layer visits",
                cfg.target_layer_ids,
                target.num_visits
            );
        }
        let checkpoint = Checkpoint {
            tensors,
            device: target.device,
            dtype: target.dtype,
            eps: cfg.rms_norm_eps,
        };
        let layers = (0..cfg.num_hidden_layers)
            .map(|index| DrafterLayer::new(&checkpoint, index, cfg))
            .collect::<Result<Vec<_>>>()?;
        let mask = checkpoint.f32("mask_embed")?;
        Ok(Self {
            layers,
            norm: checkpoint.norm("norm")?,
            head: MarkovHead::new(&checkpoint, cfg, &target)?,
            fuse: candle_nn::ops::softmax_last_dim(&checkpoint.f32("fuse_weight")?)?,
            mask_rows: mask
                .unsqueeze(0)?
                .broadcast_as((cfg.block_size - 1, cfg.hidden_size))?
                .contiguous()?,
            rope: Rope::new(
                cfg.head_dim,
                cfg.rope_theta,
                target.max_positions + cfg.block_size,
                target.device,
            )?,
            tap_visits: tap_visits.to_vec(),
            block_size: cfg.block_size,
        })
    }

    pub(super) fn tap_visits(&self) -> &[usize] {
        &self.tap_visits
    }

    pub(super) fn max_drafts(&self) -> usize {
        self.block_size - 1
    }

    pub(super) fn new_context(&self) -> SequenceContext {
        SequenceContext {
            len: 0,
            layers: self
                .layers
                .iter()
                .map(|_| LayerContext::default())
                .collect(),
            head_feature: None,
        }
    }

    // taps: one [rows, hidden] tensor per target id, for the rows right after the context's last one.
    pub(super) fn append(&self, context: &mut SequenceContext, taps: &[Tensor]) -> Result<()> {
        let taps = taps
            .iter()
            .map(|tap| tap.to_dtype(DType::F32))
            .collect::<Result<Vec<_>>>()?;
        let rows = taps[0].dim(0)?;
        // [rows, layers + 1, hidden]
        let mixed = self.fuse.broadcast_matmul(&Tensor::stack(&taps, 1)?)?;
        let mixture = |index: usize| mixed.narrow(1, index, 1)?.squeeze(1);
        for (index, (layer, stored)) in self.layers.iter().zip(&mut context.layers).enumerate() {
            let (keys, values) = layer.context(&mixture(index)?, &self.rope, context.len)?;
            stored.append(&keys, &values, layer.window)?;
        }
        context.head_feature = Some(
            self.head
                .context_norm
                .forward(&mixture(self.layers.len())?.narrow(0, rows - 1, 1)?)?,
        );
        context.len += rows;
        Ok(())
    }

    // Block states [block, hidden] for an anchor embedding [1, hidden] placed right after the context.
    fn block(&self, context: &SequenceContext, anchor_embed: &Tensor) -> Result<Tensor> {
        let mut xs = Tensor::cat(&[&anchor_embed.to_dtype(DType::F32)?, &self.mask_rows], 0)?;
        for (layer, stored) in self.layers.iter().zip(&context.layers) {
            xs = layer.forward(&xs, stored, &self.rope, context.len)?;
        }
        self.norm.forward(&xs)
    }

    // Greedy drafts [batch, drafts] u32 after `anchors` [batch] u32, whose normed embeddings are [batch, 1, hidden].
    pub(super) fn draft(
        &self,
        contexts: &[&SequenceContext],
        anchors: &Tensor,
        anchor_embeds: &Tensor,
        lm_head: &Arc<dyn QuantMethod>,
        drafts: usize,
    ) -> Result<Tensor> {
        let mut hidden = Vec::with_capacity(contexts.len());
        let mut features = Vec::with_capacity(contexts.len());
        for (row, context) in contexts.iter().enumerate() {
            let Some(feature) = &context.head_feature else {
                candle_core::bail!("Inkling2 drafter context is empty");
            };
            let block = self.block(context, &anchor_embeds.get(row)?)?;
            hidden.push(block.narrow(0, 1, drafts)?);
            features.push(feature.clone());
        }
        self.head.forward(
            &Tensor::stack(&hidden, 0)?,
            &Tensor::cat(&features, 0)?,
            anchors,
            lm_head,
        )
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    pub(in super::super) const HIDDEN: usize = 16;
    const HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 4;
    const LAYERS: usize = 3;
    const WINDOW: usize = 3;
    pub(in super::super) const BLOCK: usize = 4;
    const RANK: usize = 4;
    const VOCAB: usize = 11;
    const UNPADDED_VOCAB: usize = 10;
    const INTERMEDIATE: usize = 24;
    const VISITS: usize = 4;
    const THETA: f64 = 100.0;
    const EPS: f64 = 1e-6;
    const TOLERANCE: f32 = 1e-4;

    fn config() -> DrafterConfig {
        DrafterConfig {
            hidden_size: HIDDEN,
            num_hidden_layers: LAYERS,
            num_attention_heads: HEADS,
            num_key_value_heads: KV_HEADS,
            head_dim: HEAD_DIM,
            rms_norm_eps: EPS,
            rope_theta: THETA,
            local_layer_ids: vec![0, 2],
            sliding_window_size: WINDOW,
            block_size: BLOCK,
            markov_rank: RANK,
            markov_head_type: MARKOV_HEAD_TYPE.to_string(),
            target_layer_ids: vec![1, 2, 3, VISITS],
        }
    }

    pub(in super::super) fn random(shape: &[usize]) -> Tensor {
        Tensor::randn(0f32, 1f32, shape, &Device::Cpu).unwrap()
    }

    pub(in super::super) fn weights() -> HashMap<String, Tensor> {
        let mut tensors = HashMap::new();
        let mut add = |name: String, shape: &[usize]| {
            tensors.insert(name, random(shape));
        };
        add("fuse_weight".into(), &[LAYERS + 1, 4]);
        add("mask_embed".into(), &[HIDDEN]);
        add("norm.weight".into(), &[HIDDEN]);
        add("markov_head.dflare_norm.weight".into(), &[HIDDEN]);
        add("markov_head.hidden_out.weight".into(), &[HIDDEN, RANK]);
        add("markov_head.hidden_out.bias".into(), &[HIDDEN]);
        add("markov_head.markov_w1.weight".into(), &[VOCAB, RANK]);
        add(
            "markov_head.rnn_proj.weight".into(),
            &[HEAD_CHUNKS * RANK, 2 * RANK + 2 * HIDDEN],
        );
        add("markov_head.rnn_proj.bias".into(), &[HEAD_CHUNKS * RANK]);
        for layer in 0..LAYERS {
            let mut add = |suffix: &str, shape: &[usize]| {
                tensors.insert(format!("layers.{layer}.{suffix}.weight"), random(shape));
            };
            for norm in ["dflare_norm", "input_layernorm", "post_attention_layernorm"] {
                add(norm, &[HIDDEN]);
            }
            for norm in ["q_norm", "k_norm", "k_norm_ctx"] {
                add(&format!("self_attn.{norm}"), &[HEAD_DIM]);
            }
            add("self_attn.q_proj", &[HEADS * HEAD_DIM, HIDDEN]);
            add("self_attn.o_proj", &[HIDDEN, HEADS * HEAD_DIM]);
            for proj in ["k_proj", "v_proj", "k_proj_ctx", "v_proj_ctx"] {
                add(&format!("self_attn.{proj}"), &[KV_HEADS * HEAD_DIM, HIDDEN]);
            }
            add("mlp.gate_proj", &[INTERMEDIATE, HIDDEN]);
            add("mlp.up_proj", &[INTERMEDIATE, HIDDEN]);
            add("mlp.down_proj", &[HIDDEN, INTERMEDIATE]);
        }
        tensors
    }

    pub(in super::super) fn lm_head() -> Arc<dyn QuantMethod> {
        Arc::new(
            UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(
                random(&[VOCAB, HIDDEN]),
                None,
            )))
            .unwrap(),
        )
    }

    pub(in super::super) fn drafter(
        tensors: &HashMap<String, Tensor>,
        lm_head: &Arc<dyn QuantMethod>,
    ) -> Drafter {
        Drafter::new(
            &config(),
            tensors,
            DrafterTarget {
                lm_head,
                unpadded_vocab_size: UNPADDED_VOCAB,
                num_visits: VISITS,
                max_positions: 64,
                device: &Device::Cpu,
                dtype: DType::F32,
            },
        )
        .unwrap()
    }

    fn rms_norm(xs: &Tensor, weight: &Tensor) -> Tensor {
        let scale = (xs.sqr().unwrap().mean_keepdim(D::Minus1).unwrap() + EPS)
            .unwrap()
            .sqrt()
            .unwrap();
        xs.broadcast_div(&scale)
            .unwrap()
            .broadcast_mul(weight)
            .unwrap()
    }

    // Rotates [rows, heads, head_dim] pair by pair on the host.
    fn rope(xs: &Tensor, start: usize) -> Tensor {
        let (rows, heads, _) = xs.dims3().unwrap();
        let mut values = xs.to_vec3::<f32>().unwrap();
        let half = HEAD_DIM / 2;
        for (row, row_values) in values.iter_mut().enumerate() {
            for head in row_values.iter_mut() {
                for pair in 0..half {
                    let freq = THETA.powf(-((2 * pair) as f64) / HEAD_DIM as f64);
                    let angle = ((start + row) as f64 * freq) as f32;
                    let (a, b) = (head[pair], head[pair + half]);
                    head[pair] = a * angle.cos() - b * angle.sin();
                    head[pair + half] = a * angle.sin() + b * angle.cos();
                }
            }
        }
        Tensor::new(values, &Device::Cpu)
            .unwrap()
            .reshape((rows, heads, HEAD_DIM))
            .unwrap()
    }

    struct Reference<'a> {
        tensors: &'a HashMap<String, Tensor>,
        // one [positions, hidden] tensor per target id
        taps: &'a [Tensor],
    }

    impl Reference<'_> {
        fn weight(&self, name: &str) -> Tensor {
            self.tensors[&format!("{name}.weight")].clone()
        }

        fn linear(&self, name: &str, xs: &Tensor) -> Tensor {
            xs.matmul(&self.weight(name).t().unwrap()).unwrap()
        }

        fn mixed(&self, row: usize) -> Tensor {
            let fuse =
                candle_nn::ops::softmax_last_dim(&self.tensors["fuse_weight"].get(row).unwrap())
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
            let mut sum = self.taps[0].zeros_like().unwrap();
            for (tap, weight) in self.taps.iter().zip(fuse) {
                sum = (sum + (tap * weight as f64).unwrap()).unwrap();
            }
            sum
        }

        // One sequence of [context, block] keys with an explicit mask and keys repeated per query head.
        fn layer(&self, index: usize, xs: &Tensor, position: usize) -> Tensor {
            let name = |suffix: &str| format!("layers.{index}.{suffix}");
            let features = rms_norm(&self.mixed(index), &self.weight(&name("dflare_norm")));
            let heads = |xs: Tensor, heads: usize| {
                let rows = xs.dim(0).unwrap();
                xs.reshape((rows, heads, HEAD_DIM)).unwrap()
            };
            let context_k = rope(
                &rms_norm(
                    &heads(
                        self.linear(&name("self_attn.k_proj_ctx"), &features),
                        KV_HEADS,
                    ),
                    &self.weight(&name("self_attn.k_norm_ctx")),
                ),
                0,
            );
            let context_v = heads(
                self.linear(&name("self_attn.v_proj_ctx"), &features),
                KV_HEADS,
            );

            let hidden = rms_norm(xs, &self.weight(&name("input_layernorm")));
            let q = rope(
                &rms_norm(
                    &heads(self.linear(&name("self_attn.q_proj"), &hidden), HEADS),
                    &self.weight(&name("self_attn.q_norm")),
                ),
                position,
            );
            let k = rope(
                &rms_norm(
                    &heads(self.linear(&name("self_attn.k_proj"), &hidden), KV_HEADS),
                    &self.weight(&name("self_attn.k_norm")),
                ),
                position,
            );
            let v = heads(self.linear(&name("self_attn.v_proj"), &hidden), KV_HEADS);

            let keys = Tensor::cat(&[context_k.narrow(0, 0, position).unwrap(), k], 0).unwrap();
            let values = Tensor::cat(&[context_v.narrow(0, 0, position).unwrap(), v], 0).unwrap();
            let windowed = config().local_layer_ids.contains(&index);
            let mask = (0..position + BLOCK)
                .map(|key| {
                    if windowed && key + WINDOW < position {
                        f32::NEG_INFINITY
                    } else {
                        0.0
                    }
                })
                .collect::<Vec<_>>();
            let mask = Tensor::new(mask, &Device::Cpu).unwrap();
            let group = HEADS / KV_HEADS;
            let mut outputs = Vec::new();
            for head in 0..HEADS {
                let q = q.narrow(1, head, 1).unwrap().squeeze(1).unwrap();
                let keys = keys.narrow(1, head / group, 1).unwrap().squeeze(1).unwrap();
                let values = values
                    .narrow(1, head / group, 1)
                    .unwrap()
                    .squeeze(1)
                    .unwrap();
                let logits = (q.matmul(&keys.t().unwrap()).unwrap() / (HEAD_DIM as f64).sqrt())
                    .unwrap()
                    .broadcast_add(&mask)
                    .unwrap();
                let probs = candle_nn::ops::softmax_last_dim(&logits).unwrap();
                outputs.push(probs.matmul(&values).unwrap());
            }
            let attended = self.linear(
                &name("self_attn.o_proj"),
                &Tensor::cat(&outputs, 1).unwrap(),
            );
            let xs = (xs + attended).unwrap();
            let hidden = rms_norm(&xs, &self.weight(&name("post_attention_layernorm")));
            let gated = (self.linear(&name("mlp.gate_proj"), &hidden).silu().unwrap()
                * self.linear(&name("mlp.up_proj"), &hidden))
            .unwrap();
            (xs + self.linear(&name("mlp.down_proj"), &gated)).unwrap()
        }

        fn block(&self, anchor_embed: &Tensor, position: usize) -> Tensor {
            let mask = self.tensors["mask_embed"]
                .unsqueeze(0)
                .unwrap()
                .repeat((BLOCK - 1, 1))
                .unwrap();
            let mut xs = Tensor::cat(&[anchor_embed, &mask], 0).unwrap();
            for layer in 0..LAYERS {
                xs = self.layer(layer, &xs, position);
            }
            rms_norm(&xs, &self.weight("norm"))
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

    pub(in super::super) fn rows(taps: &[Tensor], start: usize, len: usize) -> Vec<Tensor> {
        taps.iter()
            .map(|tap| tap.narrow(0, start, len).unwrap())
            .collect()
    }

    #[test]
    fn block_matches_dense_attention_over_context_and_block() {
        let tensors = weights();
        let head = lm_head();
        let drafter = drafter(&tensors, &head);
        // long enough that windowed layers drop context and compact their buffers several times
        let positions = 4 * WINDOW_CAPACITY_FACTOR * WINDOW + 1;
        let taps = (0..4)
            .map(|_| random(&[positions, HIDDEN]))
            .collect::<Vec<_>>();
        let reference = Reference {
            tensors: &tensors,
            taps: &taps,
        };
        let anchor_embed = random(&[1, HIDDEN]);

        let mut stepwise = drafter.new_context();
        let mut chunked = drafter.new_context();
        let chunk = WINDOW + 2;
        for position in 1..=positions {
            drafter
                .append(&mut stepwise, &rows(&taps, position - 1, 1))
                .unwrap();
            if position % chunk == 0 || position == positions {
                let start = chunked.len();
                drafter
                    .append(&mut chunked, &rows(&taps, start, position - start))
                    .unwrap();
                let expected = reference.block(&anchor_embed, position);
                for context in [&stepwise, &chunked] {
                    let block = drafter.block(context, &anchor_embed).unwrap();
                    assert_eq!(block.dims(), [BLOCK, HIDDEN]);
                    assert!(max_abs_diff(&block, &expected) < TOLERANCE);
                }
            }
        }
    }

    #[test]
    fn windowed_layers_keep_a_bounded_buffer() {
        let tensors = weights();
        let head = lm_head();
        let drafter = drafter(&tensors, &head);
        let positions = 10 * WINDOW;
        let taps = (0..4)
            .map(|_| random(&[positions, HIDDEN]))
            .collect::<Vec<_>>();
        let mut context = drafter.new_context();
        drafter
            .append(&mut context, &rows(&taps, 0, positions - 1))
            .unwrap();
        drafter
            .append(&mut context, &rows(&taps, positions - 1, 1))
            .unwrap();
        assert_eq!(context.len(), positions);
        for (layer, stored) in drafter.layers.iter().zip(&context.layers) {
            match layer.window {
                Some(window) => {
                    assert!(stored.capacity() <= WINDOW_CAPACITY_FACTOR * window);
                    assert_eq!(stored.first + stored.rows, positions);
                    assert!(stored.rows >= window);
                }
                None => assert_eq!((stored.first, stored.rows), (0, positions)),
            }
        }
    }

    #[test]
    fn recurrent_head_matches_stepwise_reference() {
        let tensors = weights();
        let head = lm_head();
        let drafter = drafter(&tensors, &head);
        let drafts = BLOCK - 1;
        let hidden = random(&[drafts, HIDDEN]);
        let taps = (0..4).map(|_| random(&[1, HIDDEN])).collect::<Vec<_>>();
        let mut context = drafter.new_context();
        drafter.append(&mut context, &taps).unwrap();
        let reference = Reference {
            tensors: &tensors,
            taps: &taps,
        };
        let feature = rms_norm(
            &reference.mixed(LAYERS),
            &reference.weight("markov_head.dflare_norm"),
        );
        assert!(max_abs_diff(context.head_feature.as_ref().unwrap(), &feature) < TOLERANCE);

        let anchor = 3u32;
        let tokens = drafter
            .head
            .forward(
                &hidden.unsqueeze(0).unwrap(),
                &feature,
                &Tensor::new(&[anchor], &Device::Cpu).unwrap(),
                &head,
            )
            .unwrap()
            .to_vec2::<u32>()
            .unwrap()
            .remove(0);

        let joint_weight = reference.weight("markov_head.rnn_proj");
        let joint_bias = &tensors["markov_head.rnn_proj.bias"];
        let out_weight = reference.weight("markov_head.hidden_out");
        let out_bias = &tensors["markov_head.hidden_out.bias"];
        let embed = reference.weight("markov_head.markov_w1");
        let mut state = Tensor::zeros((1, RANK), DType::F32, &Device::Cpu).unwrap();
        let mut previous = anchor;
        let mut expected = Vec::new();
        for row in 0..drafts {
            let row_hidden = hidden.narrow(0, row, 1).unwrap();
            let input = Tensor::cat(
                &[
                    &state,
                    &embed.narrow(0, previous as usize, 1).unwrap(),
                    &row_hidden,
                    &feature,
                ],
                1,
            )
            .unwrap();
            let joint = input
                .matmul(&joint_weight.t().unwrap())
                .unwrap()
                .broadcast_add(joint_bias)
                .unwrap();
            let gate = candle_nn::ops::sigmoid(&joint.narrow(1, 0, RANK).unwrap()).unwrap();
            let candidate = joint.narrow(1, RANK, RANK).unwrap().tanh().unwrap();
            state = (&candidate + (gate * (state - &candidate).unwrap()).unwrap()).unwrap();
            let latent = joint.narrow(1, 2 * RANK, RANK).unwrap().tanh().unwrap();
            let correction = latent
                .matmul(&out_weight.t().unwrap())
                .unwrap()
                .broadcast_add(out_bias)
                .unwrap();
            let logits = head
                .forward(&(row_hidden + correction).unwrap())
                .unwrap()
                .narrow(1, 0, UNPADDED_VOCAB)
                .unwrap();
            previous = logits.argmax(D::Minus1).unwrap().to_vec1::<u32>().unwrap()[0];
            expected.push(previous);
        }
        assert_eq!(tokens, expected);
    }

    #[test]
    fn draft_returns_the_requested_number_of_tokens() {
        let tensors = weights();
        let head = lm_head();
        let drafter = drafter(&tensors, &head);
        let taps = (0..4).map(|_| random(&[5, HIDDEN])).collect::<Vec<_>>();
        let mut context = drafter.new_context();
        drafter.append(&mut context, &taps).unwrap();
        let anchor = Tensor::new(&[7u32], &Device::Cpu).unwrap();
        let anchor_embed = random(&[1, 1, HIDDEN]);
        for drafts in 1..=drafter.max_drafts() {
            let tokens = drafter
                .draft(&[&context], &anchor, &anchor_embed, &head, drafts)
                .unwrap()
                .to_vec2::<u32>()
                .unwrap()
                .remove(0);
            assert_eq!(tokens.len(), drafts);
            assert!(tokens
                .iter()
                .all(|&token| (token as usize) < UNPADDED_VOCAB));
        }
    }

    #[test]
    fn a_duplicated_context_drafts_alike_and_grows_apart() {
        let tensors = weights();
        let head = lm_head();
        let drafter = drafter(&tensors, &head);
        let prefix = 2 * WINDOW + 1;
        let taps = (0..4)
            .map(|_| random(&[prefix + 2, HIDDEN]))
            .collect::<Vec<_>>();
        let mut context = drafter.new_context();
        drafter
            .append(&mut context, &rows(&taps, 0, prefix))
            .unwrap();
        let mut restored = context.duplicate().unwrap();
        assert_eq!(restored.len(), prefix);
        assert!(restored.bytes() > 0 && restored.bytes() <= context.bytes());
        // growing the original must leave the copy at the prefix
        drafter
            .append(&mut context, &rows(&taps, prefix, 2))
            .unwrap();
        drafter
            .append(&mut restored, &rows(&taps, prefix, 2))
            .unwrap();
        let anchor = Tensor::new(&[5u32], &Device::Cpu).unwrap();
        let anchor_embed = random(&[1, 1, HIDDEN]);
        let draft = |context: &SequenceContext| {
            drafter
                .draft(&[context], &anchor, &anchor_embed, &head, BLOCK - 1)
                .unwrap()
                .to_vec2::<u32>()
                .unwrap()
        };
        assert_eq!(draft(&context), draft(&restored));
    }

    #[test]
    fn batched_drafts_match_each_sequence_alone() {
        let tensors = weights();
        let head = lm_head();
        let drafter = drafter(&tensors, &head);
        let contexts = [3, 6].map(|rows| {
            let taps = (0..4).map(|_| random(&[rows, HIDDEN])).collect::<Vec<_>>();
            let mut context = drafter.new_context();
            drafter.append(&mut context, &taps).unwrap();
            context
        });
        let anchors = Tensor::new(&[7u32, 2], &Device::Cpu).unwrap();
        let anchor_embeds = random(&[2, 1, HIDDEN]);
        let drafts = drafter.max_drafts();
        let batched = drafter
            .draft(
                &[&contexts[0], &contexts[1]],
                &anchors,
                &anchor_embeds,
                &head,
                drafts,
            )
            .unwrap()
            .to_vec2::<u32>()
            .unwrap();
        for (row, context) in contexts.iter().enumerate() {
            let alone = drafter
                .draft(
                    &[context],
                    &anchors.narrow(0, row, 1).unwrap(),
                    &anchor_embeds.narrow(0, row, 1).unwrap(),
                    &head,
                    drafts,
                )
                .unwrap()
                .to_vec2::<u32>()
                .unwrap()
                .remove(0);
            assert_eq!(batched[row], alone);
        }
    }

    #[test]
    fn rejects_targets_that_do_not_end_at_the_final_state() {
        let tensors = weights();
        let head = lm_head();
        let mut cfg = config();
        cfg.target_layer_ids = vec![1, 2, 3];
        let result = Drafter::new(
            &cfg,
            &tensors,
            DrafterTarget {
                lm_head: &head,
                unpadded_vocab_size: UNPADDED_VOCAB,
                num_visits: VISITS,
                max_positions: 64,
                device: &Device::Cpu,
                dtype: DType::F32,
            },
        );
        assert!(result.is_err());
    }
}
