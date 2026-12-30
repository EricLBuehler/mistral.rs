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
const SDPA_HEAD_DIM: u16 = 16;
const F32_TOLERANCE: f32 = 2e-6;
const F16_CACHE_TOLERANCE: f32 = 2e-4;
const F16_LOGIT_TOLERANCE: f32 = 1e-4;
const LAYERS: usize = 2;
#[cfg(feature = "metal")]
const METAL_HEAD_DIM: usize = 64;

fn compare_model(actual: &Tensor, expected: &Tensor, case: &str) -> Result<()> {
    let tolerance = if actual.dtype() == DType::F16 {
        F16_CACHE_TOLERANCE
    } else if actual.device().is_cpu() && crate::kv_cache::cpu_kv_f16() {
        F16_LOGIT_TOLERANCE
    } else {
        F32_TOLERANCE
    };
    compare(&actual.to_dtype(DType::F32)?, expected, case, tolerance)
}

fn compare(actual: &Tensor, expected: &Tensor, case: &str, tolerance: f32) -> Result<()> {
    assert_eq!(actual.dims(), expected.dims(), "{case}");
    for (i, error) in (actual.to_device(&Device::Cpu)? - expected)?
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

fn model(device: &Device, data: &HashMap<String, Tensor>) -> Result<Llama> {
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
    let vb = ShardedSafeTensors::wrap(data.clone(), DType::F32, device.clone());
    let metadata = NormalLoadingMetadata {
        mapper: Box::new(DummyDeviceMapper {
            nm_device: device.clone(),
        }),
        loading_isq: false,
        real_device: device.clone(),
        multi_progress: Arc::new(indicatif::MultiProgress::new()),
        matformer_slicing_config: None,
        rope_pairing: None,
    };
    let model = Llama::new(&cfg, vb, true, metadata, AttentionImplementation::Eager)?;
    assert!(model.device().same_device(device));
    Ok(model)
}

fn forward(model: &Llama, tokens: &Tensor, start: usize, len: usize) -> Result<Tensor> {
    let batch = tokens.dim(0)?;
    let ids = tokens
        .narrow(1, start, len)?
        .contiguous()?
        .to_dtype(DType::U32)?
        .to_device(model.device())?;
    let logits = model.forward(
        &ids,
        &mut ModelForwardContext::new(
            &vec![start; batch],
            &vec![(0, len); batch],
            &vec![start + len; batch],
            None,
            &FlashParams::empty(true),
        ),
    )?;
    assert!(logits.device().same_device(model.device()));
    Ok(logits)
}

#[test]
fn transformers_state_and_logits_after_each_step() -> Result<()> {
    check_state(&Device::Cpu)
}

#[cfg(feature = "metal")]
#[test]
fn metal_transformers_state_and_logits_after_each_step() -> Result<()> {
    check_state(&Device::new_metal(0)?)
}

fn check_state(device: &Device) -> Result<()> {
    let data = load_buffer(LLAMA, &Device::Cpu)?;
    let model = model(device, &data)?;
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
                let tensor = tensor.unwrap();
                assert!(tensor.device().same_device(device));
                compare_model(&tensor, &data[&key], &key)?;
            }
        }
        start = end;
    }
    Ok(())
}

#[test]
fn batch_orders_match_independent_transformers_logits() -> Result<()> {
    check_batch(&Device::Cpu)
}

#[cfg(feature = "metal")]
#[test]
fn metal_batch_orders_match_independent_transformers_logits() -> Result<()> {
    check_batch(&Device::new_metal(0)?)
}

fn check_batch(device: &Device) -> Result<()> {
    let data = load_buffer(LLAMA, &Device::Cpu)?;
    for order in [&[0u32, 1, 2][..], &[2, 0, 1], &[1, 1], &[2]] {
        let indices = Tensor::new(order, &Device::Cpu)?;
        let tokens = data["tokens"].index_select(&indices, 0)?;
        let expected = data["logits"].index_select(&indices, 0)?;
        for prompt in [PROMPT, tokens.dim(1)?] {
            let model = model(device, &data)?;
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
    check_attention(&Device::Cpu, None)
}

#[cfg(feature = "metal")]
#[test]
fn metal_grouped_attention_matches_pytorch_sdpa() -> Result<()> {
    let device = Device::new_metal(0)?;
    check_attention(&device, None)?;
    check_attention(&device, Some(METAL_HEAD_DIM))
}

fn check_attention(device: &Device, padded_dim: Option<usize>) -> Result<()> {
    let data = load_buffer(SDPA, &Device::Cpu)?;
    let (_, heads, length, dim) = data["q"].dims4()?;
    assert_eq!(dim, usize::from(SDPA_HEAD_DIM));
    // Zero padding reaches the fused Metal kernel while preserving dot products and the original scale.
    let pad = |name: &str| data[name].pad_with_zeros(3, 0, padded_dim.unwrap_or(dim) - dim);
    let q = pad("q")?.to_device(device)?;
    let k = pad("k")?.to_device(device)?;
    let v = pad("v")?.to_device(device)?;
    for (name, window) in [("causal", None), ("local", Some(WINDOW))] {
        let params = SdpaParams {
            n_kv_groups: heads / k.dim(1)?,
            softcap: None,
            softmax_scale: f32::from(SDPA_HEAD_DIM).sqrt().recip(),
            sliding_window: window,
            sinks: None,
        };
        let expected = pad(name)?;
        for len in [length, PROMPT, 1] {
            let start = length - len;
            let actual = Sdpa.run_attention(
                &q.narrow(2, start, len)?,
                &k,
                &v,
                &AttentionMask::CausalFlash,
                Some(&FlashParams::empty(true)),
                &params,
            )?;
            compare(
                &actual,
                &expected.narrow(2, start, len)?,
                &format!("{name}, query length {len}, padded_dim={padded_dim:?}"),
                F32_TOLERANCE,
            )?;
        }
    }
    Ok(())
}

#[test]
fn rejected_token_does_not_change_transformers_continuation() -> Result<()> {
    check_rejection(&Device::Cpu)
}

#[cfg(feature = "metal")]
#[test]
fn metal_rejected_token_does_not_change_transformers_continuation() -> Result<()> {
    check_rejection(&Device::new_metal(0)?)
}

fn check_rejection(device: &Device) -> Result<()> {
    let data = load_buffer(LLAMA, &Device::Cpu)?;
    let model = model(device, &data)?;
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
