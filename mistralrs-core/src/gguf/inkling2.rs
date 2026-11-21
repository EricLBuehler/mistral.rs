use anyhow::{bail, Context, Result};
use candle_core::quantized::gguf_file::Value;
use mistralrs_quant::{GgufArchive, GgufBindingMap, GgufTensorBinding};
use serde_json::{json, Map, Value as JsonValue};

use super::{
    arch_registry::{GgufSynthesisInputs, SynthesizedGguf},
    multimodal_binding_utils::{
        bind, metadata_string, metadata_usize, projector_type, TensorInventory,
    },
    normal_registry::RopePairing,
};
use crate::vision_models::inkling2::Config as Inkling2Config;
use crate::MultimodalLoaderType;

pub(crate) const ARCHITECTURE: &str = "inkling2";
pub(crate) const LOOP_ARCHITECTURE: &str = "inkling2_loop";
const NATIVE_TEXT_ROOT: &str = "model.llm";
const NATIVE_VISION_ROOT: &str = "model.visual";
const PROJECTOR: &str = "inkling2v";
const PATCH_EMBEDDING: &str = "v.patch_embd.weight";
const PROJECTOR_INPUT: &str = "mm.1.weight";
const EXPERT_GATE_UP_SPLIT_KEY: &str = "_mistralrs_expert_gate_up_split";
const MESSAGE_STREAMS: usize = 4;
const NVFP4_DTYPE: u32 = 40;

const LAYER_TENSORS: &[(&str, &str)] = &[
    ("attn.wq_du.weight", "attn_q.weight"),
    ("attn.wk_dv.weight", "attn_k.weight"),
    ("attn.wv_dv.weight", "attn_v.weight"),
    ("attn.wr_du.weight", "attn_rel.weight"),
    ("attn.wo_ud.weight", "attn_output.weight"),
    ("attn.gate_attn.weight", "attn_gate.weight"),
    ("attn.attn_sink_proj.weight", "attn_sink_proj.weight"),
    ("attn.q_l2_clip.scale", "attn_q_clip.weight"),
    ("attn.rel_l2_clip.scale", "attn_rel_clip.weight"),
    ("attn.k_sconv.weight_proj", "attn_k_conv_proj.weight"),
    ("attn.v_sconv.weight_proj", "attn_v_conv_proj.weight"),
    ("attn_norm.weight", "attn_norm.weight"),
    ("q_input_norm.weight", "attn_q_inp_norm.weight"),
    ("k_input_norm.weight", "attn_k_inp_norm.weight"),
    ("v_input_norm.weight", "attn_v_inp_norm.weight"),
    ("mlp_norm.weight", "ffn_norm.weight"),
    ("mlp.gate.weight", "ffn_gate_inp.weight"),
    ("mlp.gate.bias", "exp_probs_b.bias"),
];

struct ExpertTensor {
    linear: &'static str,
    packed: &'static str,
    source: &'static str,
}

const EXPERT_TENSORS: &[ExpertTensor] = &[
    ExpertTensor {
        linear: "gate_up_proj",
        packed: "w13_weight",
        source: "ffn_gate_up_exps",
    },
    ExpertTensor {
        linear: "down_proj",
        packed: "w2_weight",
        source: "ffn_down_exps",
    },
];

const CONTROLLERS: &[(&str, &str)] = &[("attn", "q"), ("k", "k"), ("v", "v"), ("mlp", "ffn")];
const CONTROLLER_TENSORS: &[(&str, &str)] = &[
    ("down_weight", "down"),
    ("forget_weight", "forget"),
    ("gain_weight", "gain"),
];

const VISION_LAYER_MODULES: &[(&str, &str)] = &[
    ("ln_1", "ln1"),
    ("ln_2", "ln2"),
    ("self_attn.q_proj", "attn_q"),
    ("self_attn.k_proj", "attn_k"),
    ("self_attn.v_proj", "attn_v"),
    ("self_attn.out_proj", "attn_out"),
    ("mlp.c_fc", "ffn_up"),
    ("mlp.c_proj", "ffn_down"),
];

fn has_projector(archive: &GgufArchive) -> bool {
    archive.contains_tensor(PATCH_EMBEDDING)
}

pub(crate) fn synthesize_inkling2(inputs: &GgufSynthesisInputs<'_>) -> Result<SynthesizedGguf> {
    let archive = inputs.archive;
    let config = prepare_config(inputs.external_config, archive)?;
    let bindings = build_bindings(archive)?;
    let preprocessor_config = match inputs.preprocessor_config {
        Some(path) => Some(std::fs::read_to_string(path)?),
        None => preprocessor_config(archive)?,
    };
    Ok(SynthesizedGguf {
        config,
        bindings,
        loader_type: MultimodalLoaderType::Inkling2,
        processor_config: None,
        preprocessor_config,
        rope_pairing: RopePairing::HalfSplit,
    })
}

fn prepare_config(external: Option<&str>, archive: &GgufArchive) -> Result<String> {
    let mut config = match external {
        Some(external) => serde_json::from_str::<JsonValue>(external)
            .context("Inkling 2 `config.json` is not valid JSON")?,
        None => synthesize_config(archive)?,
    };
    let object = config
        .as_object_mut()
        .context("Inkling 2 config must be a JSON object")?;
    if !has_projector(archive) {
        object.remove("vision_config");
    } else if !object.contains_key("vision_config") {
        object.insert("vision_config".into(), vision_config(archive)?);
    }
    object
        .get_mut("text_config")
        .and_then(JsonValue::as_object_mut)
        .context("Inkling 2 config is missing `text_config`")?
        .insert(EXPERT_GATE_UP_SPLIT_KEY.into(), json!(true));
    let config = serde_json::to_string(&config)?;
    let parsed: Inkling2Config = serde_json::from_str(&config)
        .context("Inkling 2 GGUF config is incompatible with the native loader")?;
    parsed.text_config.validate()?;
    Ok(config)
}

fn synthesize_config(archive: &GgufArchive) -> Result<JsonValue> {
    let architecture = metadata_string(archive, "general.architecture")?
        .context("GGUF metadata `general.architecture` is required")?;
    let key = |suffix: &str| format!("{architecture}.{suffix}");
    let usize_at = |suffix: &str| metadata_usize(archive, &key(suffix));
    let f64_at = |suffix: &str| metadata_f64(archive, &key(suffix));
    let blocks = usize_at("block_count")?;
    let sliding = bool_array(archive, &key("attention.sliding_window_pattern"))?;
    let heads = usize_array(archive, &key("attention.head_count"))?;
    let kv_heads = usize_array(archive, &key("attention.head_count_kv"))?;
    if sliding.len() != blocks || heads.len() != blocks || kv_heads.len() != blocks {
        bail!("Inkling 2 GGUF per-block attention metadata does not cover {blocks} blocks");
    }
    let looped = loop_layout(archive, architecture)?;
    let repeats = looped.as_ref().map_or(0, LoopLayout::repeated_blocks);
    let layers = blocks
        .checked_sub(repeats)
        .context("Inkling 2 GGUF loop repeats more blocks than it has")?;
    let first_visit = |layer: usize| match &looped {
        Some(looped) if layer >= looped.end => layer + repeats,
        _ => layer,
    };
    let per_layer = |blocks: &[usize]| {
        (0..layers)
            .map(|layer| blocks[first_visit(layer)])
            .collect::<Vec<_>>()
    };
    let (heads, kv_heads) = (per_layer(&heads), per_layer(&kv_heads));
    let sliding = (0..layers)
        .map(|layer| sliding[first_visit(layer)])
        .collect::<Vec<_>>();
    let full = sliding
        .iter()
        .position(|sliding| !sliding)
        .context("Inkling 2 GGUF has no full-attention layer")?;
    let mut text = Map::from_iter([
        ("vocab_size".into(), json!(usize_at("vocab_size")?)),
        (
            "unpadded_vocab_size".into(),
            json!(usize_at("vocab_size_unpadded")?),
        ),
        (
            "max_position_embeddings".into(),
            json!(usize_at("context_length")?),
        ),
        ("hidden_size".into(), json!(usize_at("embedding_length")?)),
        ("num_hidden_layers".into(), json!(layers)),
        ("num_attention_heads".into(), json!(heads[full])),
        ("num_key_value_heads".into(), json!(kv_heads[full])),
        ("head_dim".into(), json!(usize_at("attention.key_length")?)),
        (
            "sliding_window_size".into(),
            json!(usize_at("attention.sliding_window")?),
        ),
        (
            "d_rel".into(),
            json!(usize_at("attention.relative_length")?),
        ),
        (
            "rel_extent".into(),
            json!(usize_at("attention.relative_extent")?),
        ),
        (
            "log_scaling_n_floor".into(),
            json!(usize_at("attention.log_scale_floor")?),
        ),
        (
            "log_scaling_alpha".into(),
            json!(f64_at("attention.log_scale_alpha")?),
        ),
        (
            "rms_norm_eps".into(),
            json!(f64_at("attention.layer_norm_rms_epsilon")?),
        ),
        (
            "qk_l2_clip_threshold".into(),
            json!(f64_at("attention.qk_clip")?),
        ),
        (
            "rel_l2_clip_threshold".into(),
            json!(f64_at("attention.relative_clip")?),
        ),
        (
            "local_layer_ids".into(),
            json!((0..layers)
                .filter(|&layer| sliding[layer])
                .collect::<Vec<_>>()),
        ),
        (
            "sconv_kernel_size".into(),
            json!(usize_at("shortconv.l_cache")?),
        ),
        (
            "final_logit_softcapping".into(),
            json!(f64_at("final_logit_softcapping")?),
        ),
        (
            "n_layers_per_attn_res_block".into(),
            json!(usize_at("attn_res.block_size")?),
        ),
        ("n_routed_experts".into(), json!(usize_at("expert_count")?)),
        (
            "num_experts_per_tok".into(),
            json!(usize_at("expert_used_count")?),
        ),
        (
            "intermediate_size".into(),
            json!(usize_at("expert_feed_forward_length")?),
        ),
        (
            "mlp_gate_softcap".into(),
            json!(f64_at("activation.situ_beta")?),
        ),
        (
            "mlp_up_softcap".into(),
            json!(f64_at("activation.situ_linear_beta")?),
        ),
        ("route_scale".into(), json!(f64_at("expert_weights_scale")?)),
    ]);
    if let Some(local) = sliding.iter().position(|sliding| *sliding) {
        text.extend([
            ("swa_num_attention_heads".into(), json!(heads[local])),
            ("swa_num_key_value_heads".into(), json!(kv_heads[local])),
            (
                "swa_head_dim".into(),
                json!(usize_at("attention.key_length_swa")?),
            ),
        ]);
    }
    if let Some(looped) = &looped {
        text.insert(
            "loop_config".into(),
            json!({
                "core_start": looped.start,
                "core_end": looped.end,
                "num_passes": looped.passes,
                "gate_rank": usize_at("loop.gate_rank")?,
            }),
        );
    }
    Ok(json!({
        "text_config": text,
        "eos_token_id": metadata_usize(archive, "tokenizer.ggml.eos_token_id")?,
    }))
}

struct LoopLayout {
    start: usize,
    end: usize,
    passes: usize,
    unrolled: bool,
}

impl LoopLayout {
    // Unrolled files count one block per layer visit, so later passes repeat the core blocks.
    fn repeated_blocks(&self) -> usize {
        if self.unrolled {
            self.passes.saturating_sub(1) * self.end.saturating_sub(self.start)
        } else {
            0
        }
    }
}

fn loop_layout(archive: &GgufArchive, architecture: &str) -> Result<Option<LoopLayout>> {
    let key = |suffix: &str| format!("{architecture}.{suffix}");
    let usize_at = |suffix: &str| metadata_usize(archive, &key(suffix));
    if archive.metadata_value(&key("loop.count")).is_some() {
        if matches!(
            archive.metadata_value(&key("loop.varying")),
            Some(Value::Bool(true))
        ) {
            bail!("Inkling 2 GGUFs with a variable loop count are not supported");
        }
        return Ok(Some(LoopLayout {
            start: usize_at("loop.start")?,
            end: usize_at("loop.end")?,
            passes: usize_at("loop.count")?,
            unrolled: false,
        }));
    }
    if archive.metadata_value(&key("num_loops")).is_none() {
        return Ok(None);
    }
    Ok(Some(LoopLayout {
        start: usize_at("loop.core_start")?,
        end: usize_at("loop.core_end")?,
        passes: usize_at("num_loops")?,
        unrolled: true,
    }))
}

fn vision_config(archive: &GgufArchive) -> Result<JsonValue> {
    let usize_at = |suffix: &str| metadata_usize(archive, &format!("clip.vision.{suffix}"));
    let patch_size = usize_at("patch_size")?;
    let projection_hidden_dim = archive
        .tensor_info(PROJECTOR_INPUT)?
        .shape()
        .first()
        .copied()
        .context("Inkling 2 projector input has no rows")?;
    Ok(json!({
        "hidden_size": usize_at("embedding_length")?,
        "num_hidden_layers": usize_at("block_count")?,
        "num_attention_heads": usize_at("attention.head_count")?,
        "intermediate_size": usize_at("feed_forward_length")?,
        "native_patch_size": patch_size,
        "adapter_merge_size": usize_at("spatial_merge_size")?,
        "projection_hidden_dim": projection_hidden_dim,
        "projector_bias": archive.contains_tensor("mm.1.bias"),
        "posemb_grid_size": usize_at("image_size")? / patch_size,
        "layer_norm_eps": metadata_f64(archive, "clip.vision.attention.layer_norm_epsilon")?,
    }))
}

fn preprocessor_config(archive: &GgufArchive) -> Result<Option<String>> {
    if !has_projector(archive) {
        return Ok(None);
    }
    Ok(Some(serde_json::to_string(&json!({
        "image_mean": f64_array(archive, "clip.vision.image_mean")?,
        "image_std": f64_array(archive, "clip.vision.image_std")?,
    }))?))
}

fn build_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    let inventory = TensorInventory::from_archive(archive);
    let mut bindings = GgufBindingMap::new();
    for (target, source) in [
        ("embed.weight", "token_embd.weight"),
        ("embed_norm.weight", "token_embd_norm.weight"),
        ("norm.weight", "output_norm.weight"),
        ("unembed.weight", "output.weight"),
        ("attn_res.output_query", "output_res_query.weight"),
        ("middle_cycle_cross_pass_queries", "loop_res_query.weight"),
        (
            "middle_cycle_cross_pass_kv_queries",
            "loop_kv_res_query.weight",
        ),
    ] {
        bind(
            &inventory,
            &mut bindings,
            format!("{NATIVE_TEXT_ROOT}.{target}"),
            source,
        );
    }
    let mut query_mlp = Vec::new();
    let mut key_value = Vec::new();
    for layer in inventory.require_layers("blk.", "Inkling 2")? {
        let native = format!("{NATIVE_TEXT_ROOT}.layers.{layer}");
        let source = format!("blk.{layer}");
        for (target, role) in LAYER_TENSORS {
            bind(
                &inventory,
                &mut bindings,
                format!("{native}.{target}"),
                format!("{source}.{role}"),
            );
        }
        for expert in EXPERT_TENSORS {
            bind_experts(archive, &mut bindings, &native, &source, expert)?;
        }
        if layer > 0 {
            // the first layer reads the embeddings, so query `i` belongs to layer `i + 1`
            bind(
                &inventory,
                &mut bindings,
                format!("{NATIVE_TEXT_ROOT}.attn_res.attn_queries.{}", layer - 1),
                format!("{source}.attn_res_query.weight"),
            );
        }
        bind(
            &inventory,
            &mut bindings,
            format!("{NATIVE_TEXT_ROOT}.attn_res.mlp_queries.{layer}"),
            format!("{source}.ffn_res_query.weight"),
        );
        for (target, role) in [
            ("attn_sconv", "attn_post_conv"),
            ("mlp_sconv", "ffn_post_conv"),
        ] {
            bind_static_conv(
                &inventory,
                &mut bindings,
                format!("{native}.{target}.weight"),
                format!("{source}.{role}.weight"),
            )?;
        }
        for stream in ["k", "v"] {
            let conv = format!("{source}.attn_{stream}_conv.weight");
            if inventory.contains(&format!("{source}.attn_{stream}_conv_proj.weight")) {
                bind_dynamic_conv(
                    &inventory,
                    &mut bindings,
                    format!("{native}.attn.{stream}_sconv.static_w"),
                    conv,
                )?;
            } else {
                bind_static_conv(
                    &inventory,
                    &mut bindings,
                    format!("{native}.attn.{stream}_sconv.weight"),
                    conv,
                )?;
            }
        }
        let rel_bias = format!("{source}.attn_rel_bias.weight");
        if inventory.contains(&rel_bias) {
            bindings.insert(
                format!("{native}.attn.rel_logits_proj.proj"),
                GgufTensorBinding::tensor(rel_bias).transpose(0, 1),
            );
        }
        for (controller, stream) in CONTROLLERS {
            for (target, role) in CONTROLLER_TENSORS {
                // unrolled files keep the native controller names
                for name in [
                    format!("loop_{stream}_ctrl_{role}"),
                    format!("loop_{controller}_{role}"),
                ] {
                    bind(
                        &inventory,
                        &mut bindings,
                        format!("{native}.controllers.{controller}.{target}"),
                        format!("{source}.{name}.weight"),
                    );
                }
            }
        }
        let messages = format!("{source}.loop_msg_query.weight");
        if inventory.contains(&messages) {
            // rows are the query, key, value and mlp streams
            let rows = |start, len| GgufTensorBinding::tensor(&messages).slice(0, start, len);
            query_mlp.extend([rows(0, 1), rows(MESSAGE_STREAMS - 1, 1)]);
            key_value.push(rows(1, MESSAGE_STREAMS - 2));
        }
    }
    if !query_mlp.is_empty() {
        bindings.insert(
            format!("{NATIVE_TEXT_ROOT}.middle_cycle_cross_pass_queries"),
            GgufTensorBinding::concat(query_mlp, 0),
        );
        bindings.insert(
            format!("{NATIVE_TEXT_ROOT}.middle_cycle_cross_pass_kv_queries"),
            GgufTensorBinding::concat(key_value, 0),
        );
    }
    if has_projector(archive) {
        match projector_type(archive)? {
            Some(PROJECTOR) => {}
            other => bail!("Inkling 2 needs a `{PROJECTOR}` vision projector, got {other:?}"),
        }
        bind_vision(&inventory, &mut bindings)?;
    }
    Ok(bindings)
}

// NVFP4 experts keep their packed parts; the per-expert scale is `amax` over a denominator of one.
fn bind_experts(
    archive: &GgufArchive,
    bindings: &mut GgufBindingMap,
    native: &str,
    source: &str,
    expert: &ExpertTensor,
) -> Result<()> {
    let weight = format!("{source}.{}.weight", expert.source);
    if !archive.contains_tensor(&weight) {
        return Ok(());
    }
    let experts = format!("{native}.mlp.experts");
    if archive.tensor_info(&weight)?.dtype().raw() != NVFP4_DTYPE {
        bindings.insert(
            format!("{experts}.{}.weight", expert.linear),
            GgufTensorBinding::tensor(weight),
        );
        return Ok(());
    }
    let packed = format!("{experts}.{}", expert.packed);
    let scale = GgufTensorBinding::tensor(format!("{source}.{}.scale", expert.source));
    bindings.insert(
        format!("{packed}_outer_scale_denominator"),
        scale.clone().slice(0, 0, 1).affine(0.0, 1.0),
    );
    bindings.insert(format!("{packed}_amax"), scale);
    bindings.insert(
        format!("{packed}_scale"),
        GgufTensorBinding::nvfp4_scales(&weight),
    );
    bindings.insert(packed, GgufTensorBinding::nvfp4_codes(weight));
    Ok(())
}

// llama.cpp drops the unit channel dim of `[channels, 1, kernel]`.
fn bind_static_conv(
    inventory: &TensorInventory,
    bindings: &mut GgufBindingMap,
    native: String,
    source: String,
) -> Result<()> {
    if !inventory.contains(&source) {
        return Ok(());
    }
    let &[channels, kernel] = inventory.shape(&source)? else {
        bail!("Inkling 2 convolution `{source}` must be rank 2");
    };
    bindings.insert(
        native,
        GgufTensorBinding::tensor(source).reshape(vec![channels, 1, kernel]),
    );
    Ok(())
}

// llama.cpp stores `[kernel, channels]` taps as `[channels, kernel]` with the lag order reversed.
fn bind_dynamic_conv(
    inventory: &TensorInventory,
    bindings: &mut GgufBindingMap,
    native: String,
    source: String,
) -> Result<()> {
    let &[_, kernel] = inventory.shape(&source)? else {
        bail!("Inkling 2 convolution `{source}` must be rank 2");
    };
    let taps = (0..kernel)
        .rev()
        .map(|tap| GgufTensorBinding::tensor(&source).slice(1, tap, 1))
        .collect();
    bindings.insert(native, GgufTensorBinding::concat(taps, 1).transpose(0, 1));
    Ok(())
}

fn bind_vision(inventory: &TensorInventory, bindings: &mut GgufBindingMap) -> Result<()> {
    let backbone = format!("{NATIVE_VISION_ROOT}.backbone");
    let &[hidden, channels, patch, _] = inventory.shape(PATCH_EMBEDDING)? else {
        bail!("Inkling 2 projector `{PATCH_EMBEDDING}` must be rank 4");
    };
    // conv2d layout back to a linear over channel-last patches
    bindings.insert(
        format!("{backbone}.embeddings.patch_embedding.weight"),
        GgufTensorBinding::tensor(PATCH_EMBEDDING)
            .permute(vec![0, 2, 3, 1])
            .reshape(vec![hidden, patch * patch * channels]),
    );
    for (target, source) in [
        ("embeddings.position_embedding", "v.position_embd.weight"),
        ("embeddings.class_embedding", "v.class_embd"),
        (
            "embeddings.cls_position_embedding",
            "v.class_position_embd.weight",
        ),
        ("ln_pre.weight", "v.pre_ln.weight"),
        ("ln_pre.bias", "v.pre_ln.bias"),
    ] {
        bind(inventory, bindings, format!("{backbone}.{target}"), source);
    }
    for layer in inventory.require_layers("v.blk.", "Inkling 2 projector")? {
        let native = format!("{backbone}.layers.{layer}");
        let source = format!("v.blk.{layer}");
        for (target, role) in VISION_LAYER_MODULES {
            for suffix in ["weight", "bias"] {
                bind(
                    inventory,
                    bindings,
                    format!("{native}.{target}.{suffix}"),
                    format!("{source}.{role}.{suffix}"),
                );
            }
        }
        for (target, role) in [("ls_1", "ls1"), ("ls_2", "ls2")] {
            bind(
                inventory,
                bindings,
                format!("{native}.{target}.gamma"),
                format!("{source}.{role}.weight"),
            );
        }
    }
    for (target, index) in [("proj_in", 1), ("proj_out", 2)] {
        for suffix in ["weight", "bias"] {
            bind(
                inventory,
                bindings,
                format!("{NATIVE_VISION_ROOT}.{target}.{suffix}"),
                format!("mm.{index}.{suffix}"),
            );
        }
    }
    Ok(())
}

fn metadata_f64(archive: &GgufArchive, key: &str) -> Result<f64> {
    match archive.metadata_value(key) {
        Some(Value::F32(v)) => Ok(f64::from(*v)),
        Some(Value::F64(v)) => Ok(*v),
        Some(_) => bail!("GGUF metadata `{key}` must be a float"),
        None => bail!("GGUF metadata is missing `{key}`"),
    }
}

fn metadata_array<'a>(archive: &'a GgufArchive, key: &str) -> Result<&'a [Value]> {
    match archive.metadata_value(key) {
        Some(Value::Array(values)) => Ok(values),
        _ => bail!("GGUF metadata `{key}` must be an array"),
    }
}

fn bool_array(archive: &GgufArchive, key: &str) -> Result<Vec<bool>> {
    metadata_array(archive, key)?
        .iter()
        .map(|value| match value {
            Value::Bool(v) => Ok(*v),
            _ => bail!("GGUF metadata `{key}` must hold booleans"),
        })
        .collect()
}

fn usize_array(archive: &GgufArchive, key: &str) -> Result<Vec<usize>> {
    metadata_array(archive, key)?
        .iter()
        .map(|value| match value {
            Value::U32(v) => Ok(*v as usize),
            Value::I32(v) if *v >= 0 => Ok(*v as usize),
            Value::U64(v) => Ok(usize::try_from(*v)?),
            _ => bail!("GGUF metadata `{key}` must hold nonnegative integers"),
        })
        .collect()
}

fn f64_array(archive: &GgufArchive, key: &str) -> Result<Vec<f64>> {
    metadata_array(archive, key)?
        .iter()
        .map(|value| match value {
            Value::F32(v) => Ok(f64::from(*v)),
            Value::F64(v) => Ok(*v),
            _ => bail!("GGUF metadata `{key}` must hold floats"),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const GGUF_ENV: &str = "MISTRALRS_TEST_INKLING2_GGUF";
    const PROJECTOR_ENV: &str = "MISTRALRS_TEST_INKLING2_PROJECTOR";

    fn source_names<'a>(binding: &'a GgufTensorBinding, out: &mut Vec<&'a str>) {
        match binding {
            GgufTensorBinding::Tensor(name)
            | GgufTensorBinding::Mxfp4Blocks(name)
            | GgufTensorBinding::Mxfp4Scales(name)
            | GgufTensorBinding::Nvfp4Codes(name)
            | GgufTensorBinding::Nvfp4Scales(name) => out.push(name),
            GgufTensorBinding::Concat { inputs, .. }
            | GgufTensorBinding::Stack { inputs, .. }
            | GgufTensorBinding::Interleave { inputs, .. } => {
                inputs.iter().for_each(|input| source_names(input, out))
            }
            GgufTensorBinding::Slice { input, .. }
            | GgufTensorBinding::Transpose { input, .. }
            | GgufTensorBinding::Permute { input, .. }
            | GgufTensorBinding::Reshape { input, .. }
            | GgufTensorBinding::Affine { input, .. }
            | GgufTensorBinding::Log { input }
            | GgufTensorBinding::InverseSoftplus { input }
            | GgufTensorBinding::Cast { input, .. } => source_names(input, out),
        }
    }

    #[test]
    #[ignore = "requires MISTRALRS_TEST_INKLING2_GGUF and MISTRALRS_TEST_INKLING2_PROJECTOR"]
    fn local_inkling2_gguf_config_and_bindings_are_complete() -> Result<()> {
        let path = |env: &str| std::env::var_os(env).with_context(|| format!("set {env}"));
        let mut archive = GgufArchive::open_file(path(GGUF_ENV)?)?;
        archive.merge_component(GgufArchive::open_file(path(PROJECTOR_ENV)?)?)?;
        let parsed: Inkling2Config = serde_json::from_str(&prepare_config(None, &archive)?)?;
        let text = &parsed.text_config;
        assert!(text.expert_gate_up_split);
        assert_eq!(text.visits().len(), 48);
        assert_eq!((text.num_heads(0), text.num_heads(5)), (24, 24));
        assert!(text.is_sliding(0) && !text.is_sliding(5));
        let vision = parsed.vision_config.context("no vision tower")?;
        assert_eq!(
            (vision.posemb_grid_size, vision.projection_hidden_dim),
            (32, 4096)
        );

        let bindings = build_bindings(&archive)?;
        let mut bound = Vec::new();
        for (_, binding) in bindings.iter() {
            source_names(binding, &mut bound);
        }
        let bound = bound.into_iter().collect::<std::collections::HashSet<_>>();
        let unbound = archive
            .tensors()
            .keys()
            .filter(|name| !bound.contains(name.as_str()))
            .collect::<Vec<_>>();
        assert!(unbound.is_empty(), "unbound GGUF tensors: {unbound:?}");
        let core = text.loop_range().start;
        for native in [
            "middle_cycle_cross_pass_queries".to_string(),
            "middle_cycle_cross_pass_kv_queries".to_string(),
            format!("layers.{core}.controllers.attn.down_weight"),
            format!("layers.{core}.controllers.mlp.forget_weight"),
        ] {
            let native = format!("{NATIVE_TEXT_ROOT}.{native}");
            assert!(bindings.get(&native).is_some(), "unbound native `{native}`");
        }
        let experts = format!("{NATIVE_TEXT_ROOT}.layers.0.mlp.experts");
        for expert in EXPERT_TENSORS {
            let linear = bindings.get(&format!("{experts}.{}.weight", expert.linear));
            let packed = ["", "_scale", "_amax", "_outer_scale_denominator"]
                .map(|part| bindings.get(&format!("{experts}.{}{part}", expert.packed)));
            assert_ne!(linear.is_some(), packed.iter().all(Option::is_some));
            assert_ne!(linear.is_some(), packed.iter().any(Option::is_some));
        }
        Ok(())
    }

    const TEST_BLOCK: usize = 2;
    const TEST_LOOP: std::ops::Range<usize> = 2..4;
    const TEST_PASSES: usize = 3;
    const TEST_SLIDING: [bool; 6] = [true, false, true, true, false, false];
    const TEST_HEADS: [u32; 2] = [4, 8];

    fn loop_metadata_config(architecture: &str, unrolled: bool) -> Result<JsonValue> {
        let layers = 0..TEST_SLIDING.len();
        let blocks = if unrolled {
            let core = TEST_LOOP.cycle().take(TEST_PASSES * TEST_LOOP.len());
            (0..TEST_LOOP.start)
                .chain(core)
                .chain(TEST_LOOP.end..layers.end)
                .collect::<Vec<_>>()
        } else {
            layers.collect()
        };
        let per_block = |value: &dyn Fn(bool) -> Value| {
            Value::Array(
                blocks
                    .iter()
                    .map(|&layer| value(TEST_SLIDING[layer]))
                    .collect(),
            )
        };
        let heads = |scale: u32| {
            per_block(&move |sliding| Value::U32(TEST_HEADS[usize::from(sliding)] * scale))
        };
        let integer_keys = [
            ("vocab_size", 64),
            ("vocab_size_unpadded", 60),
            ("context_length", 4096),
            ("embedding_length", 32),
            ("attention.key_length", 8),
            ("attention.key_length_swa", 4),
            ("attention.sliding_window", 16),
            ("attention.relative_length", 4),
            ("attention.relative_extent", 16),
            ("attention.log_scale_floor", 128),
            ("shortconv.l_cache", 4),
            ("attn_res.block_size", TEST_BLOCK),
            ("expert_count", 4),
            ("expert_used_count", 2),
            ("expert_feed_forward_length", 16),
            ("loop.gate_rank", 4),
        ];
        let f32_keys = [
            ("attention.log_scale_alpha", 0.1),
            ("attention.layer_norm_rms_epsilon", 1e-6),
            ("attention.qk_clip", 22.0),
            ("attention.relative_clip", 8.0),
            ("final_logit_softcapping", 30.0),
            ("activation.situ_beta", 4.0),
            ("activation.situ_linear_beta", 25.0),
            ("expert_weights_scale", 8.0),
        ];
        let (start, end, passes) = if unrolled {
            ("loop.core_start", "loop.core_end", "num_loops")
        } else {
            ("loop.start", "loop.end", "loop.count")
        };
        let mut metadata = vec![
            ("block_count", Value::U64(blocks.len() as u64)),
            ("attention.sliding_window_pattern", per_block(&Value::Bool)),
            ("attention.head_count", heads(2)),
            ("attention.head_count_kv", heads(1)),
            (start, Value::U64(TEST_LOOP.start as u64)),
            (end, Value::U64(TEST_LOOP.end as u64)),
            (passes, Value::U64(TEST_PASSES as u64)),
        ];
        metadata.extend(integer_keys.map(|(key, value)| (key, Value::U64(value as u64))));
        metadata.extend(f32_keys.map(|(key, value)| (key, Value::F32(value))));
        let mut metadata = metadata
            .into_iter()
            .map(|(key, value)| (format!("{architecture}.{key}"), value))
            .collect::<Vec<_>>();
        metadata.extend([
            (
                "general.architecture".to_string(),
                Value::String(architecture.to_string()),
            ),
            ("tokenizer.ggml.eos_token_id".to_string(), Value::U32(1)),
        ]);
        let metadata = metadata
            .iter()
            .map(|(key, value)| (key.as_str(), value))
            .collect::<Vec<_>>();
        let mut file = tempfile::NamedTempFile::new()?;
        candle_core::quantized::gguf_file::write(file.as_file_mut(), &metadata, &[])?;
        synthesize_config(&GgufArchive::open_file(file.path())?)
    }

    #[test]
    fn unrolled_loop_metadata_matches_the_rolled_layout() -> Result<()> {
        let unrolled = loop_metadata_config(ARCHITECTURE, true)?;
        assert_eq!(unrolled, loop_metadata_config(LOOP_ARCHITECTURE, false)?);
        let text = serde_json::from_value::<Inkling2Config>(unrolled)?.text_config;
        text.validate()?;
        assert_eq!(text.num_hidden_layers, TEST_SLIDING.len());
        assert_eq!(
            text.num_visits(),
            TEST_SLIDING.len() + (TEST_PASSES - 1) * TEST_LOOP.len()
        );
        assert_eq!(text.loop_range(), TEST_LOOP);
        for (layer, sliding) in TEST_SLIDING.into_iter().enumerate() {
            assert_eq!(text.is_sliding(layer), sliding);
            let heads = TEST_HEADS[usize::from(sliding)] as usize;
            assert_eq!(
                (text.num_heads(layer), text.num_kv_heads(layer)),
                (2 * heads, heads)
            );
        }
        Ok(())
    }
}
