#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::sync::Arc;

use candle_core::{DType, Device, Result, Tensor};
use candle_nn::{LayerNorm, Linear, Module};
use mistralrs_quant::{QuantMethod, ShardedVarBuilder};

use super::config::VisionConfig;
use crate::{
    attention::{AttentionMask, SdpaParams},
    layers::{layer_norm, Sdpa},
    pipeline::text_models_inputs_processor::FlashParams,
    utils::unvarbuilder::UnVarBuilder,
};

const BILINEAR_TAPS: usize = 4;

// Host-side layout of a packed batch of images: one class token, then the patches of each image.
struct PackedLayout {
    // Packed sequence index of every patch.
    patch_index: Tensor,
    // [patches, 4] taps into the flattened position grid and their weights
    interp_indices: Tensor,
    interp_weights: Tensor,
    cos: Tensor,
    sin: Tensor,
    // Packed sequence length of each image, class token included.
    image_lens: Vec<usize>,
    num_patches: usize,
}

fn axis_taps(index: usize, size: usize, side: usize) -> ([usize; 2], [f32; 2]) {
    let src = (index as f32 + 0.5) * side as f32 / size as f32 - 0.5;
    let floor = src.floor();
    let frac = src - floor;
    let clamp = |tap: f32| tap.clamp(0.0, (side - 1) as f32) as usize;
    ([clamp(floor), clamp(floor + 1.0)], [1.0 - frac, frac])
}

impl PackedLayout {
    // `grids` holds (rows, cols) per image in language model tokens.
    fn new(
        cfg: &VisionConfig,
        inv_freq: &[f32],
        grids: &[(usize, usize)],
        device: &Device,
    ) -> Result<Self> {
        let merge = cfg.adapter_merge_size;
        let side = cfg.posemb_grid_size;
        let rope_dim = 4 * inv_freq.len();
        let num_patches = grids
            .iter()
            .map(|(rows, cols)| rows * cols * merge * merge)
            .sum();
        let seq_len = num_patches + grids.len();

        let mut patch_index = Vec::with_capacity(num_patches);
        let mut interp_indices = Vec::with_capacity(num_patches * BILINEAR_TAPS);
        let mut interp_weights = Vec::with_capacity(num_patches * BILINEAR_TAPS);
        let mut cos = vec![1f32; seq_len * rope_dim];
        let mut sin = vec![0f32; seq_len * rope_dim];
        let mut image_lens = Vec::with_capacity(grids.len());
        let mut cursor = 0;
        for &(token_rows, token_cols) in grids {
            let (height, width) = (token_rows * merge, token_cols * merge);
            image_lens.push(height * width + 1);
            cursor += 1;
            // Patches arrive grouped by language model token: block row, block col, then row and col inside it.
            for block in 0..token_rows * token_cols {
                for inner in 0..merge * merge {
                    let row = (block / token_cols) * merge + inner / merge;
                    let col = (block % token_cols) * merge + inner % merge;
                    let (h_taps, h_weights) = axis_taps(row, height, side);
                    let (w_taps, w_weights) = axis_taps(col, width, side);
                    for (h_tap, h_weight) in h_taps.iter().zip(h_weights) {
                        for (w_tap, w_weight) in w_taps.iter().zip(w_weights) {
                            interp_indices.push((h_tap * side + w_tap) as u32);
                            interp_weights.push(h_weight * w_weight);
                        }
                    }
                    // Patches are 1-indexed so the class token keeps (0, 0); width angles come first.
                    let base = cursor * rope_dim;
                    for (axis, position) in
                        [(col + 1) as f32, (row + 1) as f32].into_iter().enumerate()
                    {
                        for (freq_idx, freq) in inv_freq.iter().enumerate() {
                            let angle = position * freq;
                            let offset = base + 2 * (axis * inv_freq.len() + freq_idx);
                            cos[offset..offset + 2].fill(angle.cos());
                            sin[offset..offset + 2].fill(angle.sin());
                        }
                    }
                    patch_index.push(cursor as u32);
                    cursor += 1;
                }
            }
        }

        Ok(Self {
            patch_index: Tensor::from_vec(patch_index, num_patches, device)?,
            interp_indices: Tensor::from_vec(interp_indices, num_patches * BILINEAR_TAPS, device)?,
            interp_weights: Tensor::from_vec(
                interp_weights,
                (num_patches, BILINEAR_TAPS, 1),
                device,
            )?,
            cos: Tensor::from_vec(cos, (seq_len, 1, rope_dim), device)?,
            sin: Tensor::from_vec(sin, (seq_len, 1, rope_dim), device)?,
            image_lens,
            num_patches,
        })
    }
}

fn rotate_pairwise(xs: &Tensor) -> Result<Tensor> {
    let dims = xs.dims().to_vec();
    let pairs = xs.reshape(((), 2))?;
    let first = pairs.narrow(1, 0, 1)?;
    let second = pairs.narrow(1, 1, 1)?;
    Tensor::cat(&[second.neg()?, first], 1)?.reshape(dims)
}

struct Attention {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    out_proj: Arc<dyn QuantMethod>,
    num_heads: usize,
    head_dim: usize,
}

impl Attention {
    fn new(cfg: &VisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let dim = cfg.hidden_size;
        let proj = |name: &str| mistralrs_quant::linear(dim, dim, &None, vb.pp(name));
        Ok(Self {
            q_proj: proj("q_proj")?,
            k_proj: proj("k_proj")?,
            v_proj: proj("v_proj")?,
            out_proj: proj("out_proj")?,
            num_heads: cfg.num_attention_heads,
            head_dim: cfg.head_dim(),
        })
    }

    fn rotate(&self, xs: &Tensor, layout: &PackedLayout) -> Result<Tensor> {
        let dtype = xs.dtype();
        let xs = xs
            .reshape(((), self.num_heads, self.head_dim))?
            .to_dtype(DType::F32)?;
        (xs.broadcast_mul(&layout.cos)? + rotate_pairwise(&xs)?.broadcast_mul(&layout.sin)?)?
            .to_dtype(dtype)
    }

    fn forward(&self, xs: &Tensor, layout: &PackedLayout) -> Result<Tensor> {
        let seq_len = xs.dim(0)?;
        let q = self.rotate(&self.q_proj.forward(xs)?, layout)?;
        let k = self.rotate(&self.k_proj.forward(xs)?, layout)?;
        let v = self
            .v_proj
            .forward(xs)?
            .reshape((seq_len, self.num_heads, self.head_dim))?;
        let params = SdpaParams {
            n_kv_groups: 1,
            sliding_window: None,
            softcap: None,
            softmax_scale: 1.0 / (self.head_dim as f32).sqrt(),
            sinks: None,
        };
        let flash_params = FlashParams::empty(false);
        let mut outputs = Vec::with_capacity(layout.image_lens.len());
        let mut start = 0;
        // Images only attend within themselves.
        for &len in &layout.image_lens {
            let heads = |states: &Tensor| {
                states
                    .narrow(0, start, len)?
                    .transpose(0, 1)?
                    .unsqueeze(0)?
                    .contiguous()
            };
            let attended = Sdpa.run_attention(
                &heads(&q)?,
                &heads(&k)?,
                &heads(&v)?,
                &AttentionMask::Bidirectional,
                Some(&flash_params),
                &params,
            )?;
            outputs.push(attended.squeeze(0)?.transpose(0, 1)?.reshape((len, ()))?);
            start += len;
        }
        self.out_proj.forward(&Tensor::cat(&outputs, 0)?)
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.pp("q_proj").add(&self.q_proj);
        uvb.pp("k_proj").add(&self.k_proj);
        uvb.pp("v_proj").add(&self.v_proj);
        uvb.pp("out_proj").add(&self.out_proj);
        uvb.to_safetensors()
    }
}

struct EncoderLayer {
    ln_1: LayerNorm,
    ln_2: LayerNorm,
    attn: Attention,
    fc: Arc<dyn QuantMethod>,
    proj: Arc<dyn QuantMethod>,
    scale_1: Tensor,
    scale_2: Tensor,
}

impl EncoderLayer {
    fn new(cfg: &VisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let dim = cfg.hidden_size;
        let vb_mlp = vb.pp("mlp");
        Ok(Self {
            ln_1: layer_norm(dim, cfg.layer_norm_eps, vb.pp("ln_1"))?,
            ln_2: layer_norm(dim, cfg.layer_norm_eps, vb.pp("ln_2"))?,
            attn: Attention::new(cfg, vb.pp("self_attn"))?,
            fc: mistralrs_quant::linear(dim, cfg.intermediate_size(), &None, vb_mlp.pp("c_fc"))?,
            proj: mistralrs_quant::linear(
                cfg.intermediate_size(),
                dim,
                &None,
                vb_mlp.pp("c_proj"),
            )?,
            scale_1: vb.pp("ls_1").get(dim, "gamma")?,
            scale_2: vb.pp("ls_2").get(dim, "gamma")?,
        })
    }

    fn forward(&self, xs: &Tensor, layout: &PackedLayout) -> Result<Tensor> {
        let attended = self.attn.forward(&self.ln_1.forward(xs)?, layout)?;
        let xs = (xs + attended.broadcast_mul(&self.scale_1)?)?;
        let mlp = self
            .proj
            .forward(&self.fc.forward(&self.ln_2.forward(&xs)?)?.gelu_erf()?)?;
        &xs + mlp.broadcast_mul(&self.scale_2)?
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.pp("ln_1").add(&self.ln_1);
        uvb.pp("ln_2").add(&self.ln_2);
        uvb.pp("self_attn").extend(self.attn.residual_tensors());
        uvb.pp("mlp").pp("c_fc").add(&self.fc);
        uvb.pp("mlp").pp("c_proj").add(&self.proj);
        uvb.pp("ls_1").add_tensor("gamma", self.scale_1.clone());
        uvb.pp("ls_2").add_tensor("gamma", self.scale_2.clone());
        uvb.to_safetensors()
    }
}

pub struct VisionModel {
    // Its input width is no multiple of a quantization block, so it stays a plain weight.
    patch_embedding: Linear,
    position_embedding: Tensor,
    class_embedding: Tensor,
    cls_position_embedding: Tensor,
    ln_pre: LayerNorm,
    layers: Vec<EncoderLayer>,
    proj_in: Arc<dyn QuantMethod>,
    proj_out: Arc<dyn QuantMethod>,
    inv_freq: Vec<f32>,
    cfg: VisionConfig,
    dtype: DType,
}

impl VisionModel {
    pub fn new(cfg: &VisionConfig, text_hidden_size: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let dim = cfg.hidden_size;
        let vb_backbone = vb.pp("backbone");
        let vb_embed = vb_backbone.pp("embeddings");
        let patch_dim = cfg.num_channels * cfg.native_patch_size.pow(2);
        let merged_dim = dim * cfg.adapter_merge_size.pow(2);
        let projector = |in_dim: usize, out_dim: usize, name: &str| {
            if cfg.projector_bias {
                mistralrs_quant::linear(in_dim, out_dim, &None, vb.pp(name))
            } else {
                mistralrs_quant::linear_no_bias(in_dim, out_dim, &None, vb.pp(name))
            }
        };
        let vb_layers = vb_backbone.pp("layers");
        let layers = (0..cfg.num_hidden_layers)
            .map(|idx| EncoderLayer::new(cfg, vb_layers.pp(idx)))
            .collect::<Result<Vec<_>>>()?;
        // Axial RoPE: half of each head rotates by column, half by row, sharing one frequency set.
        let spatial_dim = cfg.head_dim() / 2;
        let inv_freq = (0..spatial_dim)
            .step_by(2)
            .map(|i| 1.0 / cfg.rope_theta.powf(i as f64 / spatial_dim as f64) as f32)
            .collect();
        Ok(Self {
            patch_embedding: Linear::new(
                vb_embed
                    .pp("patch_embedding")
                    .get((dim, patch_dim), "weight")?,
                None,
            ),
            position_embedding: vb_embed
                .get((cfg.posemb_grid_size.pow(2), dim), "position_embedding")?,
            class_embedding: vb_embed.get(dim, "class_embedding")?,
            cls_position_embedding: vb_embed.get(dim, "cls_position_embedding")?,
            ln_pre: layer_norm(dim, cfg.layer_norm_eps, vb_backbone.pp("ln_pre"))?,
            layers,
            proj_in: projector(merged_dim, cfg.projection_hidden_dim, "proj_in")?,
            proj_out: projector(cfg.projection_hidden_dim, text_hidden_size, "proj_out")?,
            inv_freq,
            cfg: cfg.clone(),
            dtype: vb.dtype(),
        })
    }

    // pixel_values: [tokens, token_patch, token_patch, channels]; returns one feature per token.
    pub fn forward(&self, pixel_values: &Tensor, grids: &[(usize, usize)]) -> Result<Tensor> {
        let device = self.position_embedding.device();
        let (merge, patch) = (self.cfg.adapter_merge_size, self.cfg.native_patch_size);
        let layout = PackedLayout::new(&self.cfg, &self.inv_freq, grids, device)?;
        let (tokens, _, _, channels) = pixel_values.dims4()?;
        if tokens * merge * merge != layout.num_patches {
            candle_core::bail!(
                "Inkling2 got {tokens} image tokens for grids covering {} patches",
                layout.num_patches
            );
        }
        let patches = pixel_values
            .to_device(device)?
            .to_dtype(self.dtype)?
            .reshape((tokens, merge, patch, merge, patch, channels))?
            .transpose(2, 3)?
            .contiguous()?
            .reshape((layout.num_patches, patch * patch * channels))?;
        let positions = self
            .position_embedding
            .index_select(&layout.interp_indices, 0)?
            .reshape((layout.num_patches, BILINEAR_TAPS, ()))?
            .to_dtype(DType::F32)?
            .broadcast_mul(&layout.interp_weights)?
            .sum(1)?
            .to_dtype(self.dtype)?;
        let patch_embeds = (self.patch_embedding.forward(&patches)? + positions)?;

        let dim = self.cfg.hidden_size;
        let class_token = (&self.class_embedding + &self.cls_position_embedding)?.unsqueeze(0)?;
        let mut pieces = Vec::with_capacity(2 * grids.len());
        let mut start = 0;
        for &len in &layout.image_lens {
            pieces.push(class_token.clone());
            pieces.push(patch_embeds.narrow(0, start, len - 1)?);
            start += len - 1;
        }
        let mut xs = self.ln_pre.forward(&Tensor::cat(&pieces, 0)?)?;
        for layer in &self.layers {
            xs = layer.forward(&xs, &layout)?;
        }
        let merged = xs
            .index_select(&layout.patch_index, 0)?
            .reshape((tokens, merge * merge * dim))?;
        self.proj_out
            .forward(&self.proj_in.forward(&merged)?.gelu_erf()?)
    }

    pub fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let uvb_backbone = uvb.pp("backbone");
        let uvb_embed = uvb_backbone.pp("embeddings");
        uvb_embed.pp("patch_embedding").add(&self.patch_embedding);
        uvb_embed.add_tensor("position_embedding", self.position_embedding.clone());
        uvb_embed.add_tensor("class_embedding", self.class_embedding.clone());
        uvb_embed.add_tensor(
            "cls_position_embedding",
            self.cls_position_embedding.clone(),
        );
        uvb_backbone.pp("ln_pre").add(&self.ln_pre);
        for (idx, layer) in self.layers.iter().enumerate() {
            uvb_backbone
                .pp("layers")
                .pp(idx)
                .extend(layer.residual_tensors());
        }
        uvb.pp("proj_in").add(&self.proj_in);
        uvb.pp("proj_out").add(&self.proj_out);
        uvb.to_safetensors()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bilinear_taps_match_half_pixel_resampling() {
        let (taps, weights) = axis_taps(0, 64, 32);
        assert_eq!(taps, [0, 0]);
        assert!((weights[0] - 0.25).abs() < 1e-6 && (weights[1] - 0.75).abs() < 1e-6);
        let (taps, weights) = axis_taps(3, 64, 32);
        assert_eq!(taps, [1, 2]);
        assert!((weights[0] - 0.75).abs() < 1e-6 && (weights[1] - 0.25).abs() < 1e-6);
    }
}
