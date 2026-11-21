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
// Converters older than the upstream llama.cpp port unroll the loop into extra blocks.
const UNROLLED_LOOP_TENSOR: &str = "loop_res_query.weight";
const MESSAGE_STREAMS: usize = 4;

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
    ("mlp.experts.gate_up_proj.weight", "ffn_gate_up_exps.weight"),
    ("mlp.experts.down_proj.weight", "ffn_down_exps.weight"),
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
    if archive.contains_tensor(UNROLLED_LOOP_TENSOR) {
        bail!(
            "this Inkling 2 GGUF unrolls its loop, a layout llama.cpp dropped; \
             use a `{LOOP_ARCHITECTURE}` GGUF from a current converter"
        );
    }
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
    let layers = usize_at("block_count")?;
    let sliding = bool_array(archive, &key("attention.sliding_window_pattern"))?;
    let heads = usize_array(archive, &key("attention.head_count"))?;
    let kv_heads = usize_array(archive, &key("attention.head_count_kv"))?;
    if sliding.len() != layers || heads.len() != layers || kv_heads.len() != layers {
        bail!("Inkling 2 GGUF per-layer attention metadata does not cover {layers} layers");
    }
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
    if archive.metadata_value(&key("loop.count")).is_some() {
        if matches!(
            archive.metadata_value(&key("loop.varying")),
            Some(Value::Bool(true))
        ) {
            bail!("Inkling 2 GGUFs with a variable loop count are not supported");
        }
        text.insert(
            "loop_config".into(),
            json!({
                "core_start": usize_at("loop.start")?,
                "core_end": usize_at("loop.end")?,
                "num_passes": usize_at("loop.count")?,
                "gate_rank": usize_at("loop.gate_rank")?,
            }),
        );
    }
    Ok(json!({
        "text_config": text,
        "eos_token_id": metadata_usize(archive, "tokenizer.ggml.eos_token_id")?,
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
                bind(
                    &inventory,
                    &mut bindings,
                    format!("{native}.controllers.{controller}.{target}"),
                    format!("{source}.loop_{stream}_ctrl_{role}.weight"),
                );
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
            | GgufTensorBinding::Mxfp4Scales(name) => out.push(name),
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
        Ok(())
    }
}
