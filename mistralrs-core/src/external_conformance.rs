use crate::{
    attention::{AttentionMask, Sdpa, SdpaParams},
    device_map::DummyDeviceMapper,
    layers::Activation,
    models::llama::{Config, Llama},
    paged_attention::AttentionImplementation,
    pipeline::{
        text_models_inputs_processor::FlashParams, ModelForwardContext, NormalLoadingMetadata,
        NormalModel,
    },
};
use candle_core::{safetensors::load_buffer, DType, Device, Result, Tensor};
use mistralrs_quant::ShardedSafeTensors;
use std::{collections::HashMap, sync::Arc};

const LLAMA: &[u8] = include_bytes!("../tests/fixtures/llama.safetensors");
const SDPA: &[u8] = include_bytes!("../tests/fixtures/sdpa.safetensors");
const PROMPT: usize = 3;
const WINDOW: usize = 3;
const F32_TOLERANCE: f32 = 2e-6;
const F16_CACHE_TOLERANCE: f32 = 2e-4;
const F16_LOGIT_TOLERANCE: f32 = 1e-4;
const LAYERS: usize = 2;

fn compare_model(actual: &Tensor, expected: &Tensor, case: &str) -> Result<()> {
    let tolerance = if actual.dtype() == DType::F16 {
        F16_CACHE_TOLERANCE
    } else if crate::kv_cache::cpu_kv_f16() {
        F16_LOGIT_TOLERANCE
    } else {
        F32_TOLERANCE
    };
    compare(&actual.to_dtype(DType::F32)?, expected, case, tolerance)
}

fn compare(actual: &Tensor, expected: &Tensor, case: &str, tolerance: f32) -> Result<()> {
    assert_eq!(actual.dims(), expected.dims(), "{case}");
    for (i, error) in (actual - expected)?
        .abs()?
        .flatten_all()?
        .to_vec1::<f32>()?
        .into_iter()
        .enumerate()
    {
        assert!(error <= tolerance, "{case}, element {i}, error {error}");
    }
    Ok(())
}

fn model(data: &HashMap<String, Tensor>) -> Result<Llama> {
    let cfg = Config {
        hidden_act: Activation::Silu,
        vocab_size: 32,
        hidden_size: 16,
        intermediate_size: 32,
        num_hidden_layers: LAYERS,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        max_position_embeddings: 32,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.,
        ..Default::default()
    };
    let vb = ShardedSafeTensors::wrap(data.clone(), DType::F32, Device::Cpu);
    let metadata = NormalLoadingMetadata {
        mapper: Box::new(DummyDeviceMapper {
            nm_device: Device::Cpu,
        }),
        loading_isq: false,
        real_device: Device::Cpu,
        multi_progress: Arc::new(indicatif::MultiProgress::new()),
        matformer_slicing_config: None,
        rope_pairing: None,
    };
    Llama::new(&cfg, vb, true, metadata, AttentionImplementation::Eager)
}

fn forward(model: &Llama, tokens: &Tensor, start: usize, len: usize) -> Result<Tensor> {
    let batch = tokens.dim(0)?;
    let ids = tokens
        .narrow(1, start, len)?
        .contiguous()?
        .to_dtype(DType::U32)?;
    model.forward(
        &ids,
        &mut ModelForwardContext::new(
            &vec![start; batch],
            &vec![(0, len); batch],
            &vec![start + len; batch],
            None,
            &FlashParams::empty(true),
        ),
    )
}

#[test]
fn transformers_state_and_logits_after_each_step() -> Result<()> {
    let data = load_buffer(LLAMA, &Device::Cpu)?;
    let model = model(&data)?;
    let tokens = &data["tokens"];
    let mut start = 0;
    for end in PROMPT..=tokens.dim(1)? {
        let len = end - start;
        let logits = forward(&model, tokens, start, len)?;
        compare_model(
            &logits,
            &data["logits"].narrow(1, start, len)?,
            &format!("logits at {end}"),
        )?;
        let cache = model.cache().normal();
        assert_eq!(cache.0.len(), LAYERS);
        for (layer, kv) in cache.0.iter().enumerate() {
            assert_eq!(kv.current_seq_len(), end);
            for (name, tensor) in [("k", kv.k()?), ("v", kv.v()?)] {
                let key = format!("{name}.{end}.{layer}");
                compare_model(&tensor.unwrap(), &data[&key], &key)?;
            }
        }
        start = end;
    }
    Ok(())
}

#[test]
fn batch_orders_match_independent_transformers_logits() -> Result<()> {
    let data = load_buffer(LLAMA, &Device::Cpu)?;
    for order in [&[0u32, 1, 2][..], &[2, 0, 1], &[1, 1], &[2]] {
        let indices = Tensor::new(order, &Device::Cpu)?;
        let tokens = data["tokens"].index_select(&indices, 0)?;
        let expected = data["logits"].index_select(&indices, 0)?;
        for prompt in [PROMPT, tokens.dim(1)?] {
            let model = model(&data)?;
            let mut outputs = vec![forward(&model, &tokens, 0, prompt)?];
            for start in prompt..tokens.dim(1)? {
                outputs.push(forward(&model, &tokens, start, 1)?);
            }
            compare_model(
                &Tensor::cat(&outputs, 1)?,
                &expected,
                &format!("order {order:?}, prompt {prompt}"),
            )?;
        }
    }
    Ok(())
}

#[test]
fn grouped_attention_matches_pytorch_sdpa() -> Result<()> {
    let data = load_buffer(SDPA, &Device::Cpu)?;
    let (q, k, v) = (&data["q"], &data["k"], &data["v"]);
    let (_, heads, length, dim) = q.dims4()?;
    for (name, window) in [("causal", None), ("local", Some(WINDOW))] {
        let params = SdpaParams {
            n_kv_groups: heads / k.dim(1)?,
            softcap: None,
            softmax_scale: (dim as f32).sqrt().recip(),
            sliding_window: window,
            sinks: None,
        };
        for len in [length, PROMPT, 1] {
            let start = length - len;
            let actual = Sdpa.run_attention(
                &q.narrow(2, start, len)?,
                k,
                v,
                &AttentionMask::CausalFlash,
                Some(&FlashParams::empty(true)),
                &params,
            )?;
            compare(
                &actual,
                &data[name].narrow(2, start, len)?,
                &format!("{name}, query length {len}"),
                F32_TOLERANCE,
            )?;
        }
    }
    Ok(())
}

#[test]
fn rejected_token_does_not_change_transformers_continuation() -> Result<()> {
    let data = load_buffer(LLAMA, &Device::Cpu)?;
    let model = model(&data)?;
    let tokens = data["tokens"].narrow(0, 0, 1)?;
    let _ = forward(&model, &tokens, 0, PROMPT)?;
    let snapshots = model
        .cache()
        .normal()
        .0
        .iter()
        .map(|kv| kv.snapshot())
        .collect::<Result<Vec<_>>>()?;
    let rejected = tokens.zeros_like()?;
    let _ = forward(&model, &rejected, PROMPT, 1)?;
    for (kv, snapshot) in model.cache().normal().0.iter_mut().zip(snapshots) {
        kv.restore_after_speculative_append(&snapshot, None, PROMPT, 0, 1)?;
    }
    for start in PROMPT..tokens.dim(1)? {
        let logits = forward(&model, &tokens, start, 1)?;
        compare_model(
            &logits,
            &data["logits"].narrow(0, 0, 1)?.narrow(1, start, 1)?,
            &format!("after rejection at {start}"),
        )?;
    }
    Ok(())
}
