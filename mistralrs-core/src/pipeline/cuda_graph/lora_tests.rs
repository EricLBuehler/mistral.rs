use std::collections::HashMap;

use candle_nn::Linear;
use futures::FutureExt;
use mistralrs_quant::{
    maybe_wrap_dynamic_lora, with_lora_execution, LoraLayerRegistry, LoraLinearSpec, QuantMethod,
    QuantMethodConfig, ShardedSafeTensors, UnquantLinear, LORA_BASE_SLOT,
};

use super::*;
use crate::{DynamicLoraRuntime, LoraRuntimeConfig};

const FEATURES: usize = 2;
const ADAPTER_SCALE: f32 = 2.0;
const ALIAS: &str = "resident";

// A rank-1 adapter adding `ADAPTER_SCALE * x[0]` to the first output of `proj`.
fn write_adapter(dir: &std::path::Path) -> anyhow::Result<()> {
    std::fs::write(
        dir.join("adapter_config.json"),
        r#"{"r":1,"lora_alpha":1,"target_modules":["proj"]}"#,
    )?;
    let tensors = HashMap::from([
        (
            "base_model.model.proj.lora_A.weight".to_string(),
            Tensor::new(&[[1f32, 0.]], &Device::Cpu)?,
        ),
        (
            "base_model.model.proj.lora_B.weight".to_string(),
            Tensor::new(&[[ADAPTER_SCALE], [0.]], &Device::Cpu)?,
        ),
    ]);
    candle_core::safetensors::save(&tensors, dir.join("adapter_model.safetensors"))?;
    Ok(())
}

fn identity_runtime(
    device: &Device,
) -> anyhow::Result<(Arc<DynamicLoraRuntime>, Arc<dyn QuantMethod>)> {
    let layers = Arc::new(LoraLayerRegistry::new());
    let vb = ShardedSafeTensors::wrap_with_dummy_regexes(
        HashMap::new(),
        DType::F32,
        device.clone(),
        None,
    )
    .with_lora_registry(layers.clone())
    .pp("proj");
    let base: Arc<dyn QuantMethod> = Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
        Linear::new(Tensor::eye(FEATURES, DType::F32, device)?, None),
    ))?);
    let layer = maybe_wrap_dynamic_lora(&vb, base, LoraLinearSpec::replicated(FEATURES, FEATURES))?;
    layers.finalize()?;
    let runtime = Arc::new(DynamicLoraRuntime::new(
        layers,
        LoraRuntimeConfig::default(),
        true,
    )?);
    Ok((runtime, layer))
}

#[test]
fn unload_without_traffic_frees_the_adapter_its_graphs_pinned() -> anyhow::Result<()> {
    const TOKEN: u16 = 7;
    let _exclusive = super::tests::exclusive_cuda();
    let device = Device::new_cuda(0)?;
    let (runtime, layer) = identity_runtime(&device)?;
    let adapter_dir = tempfile::tempdir()?;
    write_adapter(adapter_dir.path())?;
    runtime.load_from_directory(ALIAS, adapter_dir.path())?;
    let changed = runtime.resident_changed();
    assert!(changed.notified().now_or_never().is_some());
    let slot = runtime.resolve_alias(ALIAS)?.slot();

    let metadata = Arc::new(DecodePagedRows {
        slot_mappings: vec![vec![0]],
        block_tables: BlockTableSnapshot::from_owned_sequence_tables(vec![vec![0]], 1),
        context_lens: vec![1],
        full_context_lens: vec![1],
        query_len: 1,
        block_size: 32,
        use_standard_metadata: false,
        max_paged_context_len: 32,
        sliding_window: None,
        decode_window: 1,
        devices: vec![device.clone()],
        num_kv_heads: 1,
    })
    .build_materialized()?;
    let initial_ids = Tensor::from_vec(vec![1u32], (1, 1), &device)?;
    let key = CudaDecodeGraphKey::new(&initial_ids, &metadata, 32, RecurrentBatchKind::Decode)?
        .with_adapters(CudaGraphAdapterFlavor::Lora {
            epoch: runtime.resident_epoch(),
        });
    let lora = CudaGraphLoraBinding::new(&runtime.site_devices(), &[slot], |buffers| {
        runtime.graph_execution(&[slot], buffers)
    })?;
    let execution = lora.execution().clone();
    let adapter = Arc::downgrade(
        execution
            .resident()
            .adapter(slot)
            .expect("loaded adapter is resident"),
    );
    let ones = Tensor::ones((1, FEATURES), DType::F32, &device)?;
    let forward = |input_ids: &Tensor| {
        let hidden = input_ids.to_dtype(DType::F32)?.broadcast_mul(&ones)?;
        with_lora_execution(Some(execution.clone()), || layer.forward(&hidden))
    };
    let warmup_logits = {
        let _htod_cache = device.as_cuda_device()?.enable_cuda_graph_htod_cache();
        forward(&initial_ids)?
    };
    let entry = capture_cuda_decode_graph(
        CudaDecodeGraphCaptureCtx {
            key: key.clone(),
            input_ids: &initial_ids,
            seqlen_offsets: &[0],
            position_ids: &[1],
            block_size: 32,
            kv_cache: &[],
            metadata: &metadata,
            model_metadata: None,
            activation_dtype: DType::F32,
            warmup_logits: &warmup_logits,
            state_indices: None,
            lora: Some(lora),
            real_batch: 1,
        },
        |input_ids, _| forward(input_ids),
    )?;
    drop(execution);
    let mut state = CudaDecodeGraphState::default();
    state.observe_adapter_epoch(runtime.resident_epoch());
    state.insert(entry);

    let step = |row_slot: u32| -> candle_core::Result<CudaGraphDecodeStep> {
        Ok(CudaGraphDecodeStep {
            input_ids: Tensor::from_vec(vec![u32::from(TOKEN)], (1, 1), &device)?,
            seqlen_offsets: vec![0],
            context_lens: vec![(0, 1)],
            position_ids: vec![1],
            metadata: metadata.clone(),
            state_indices: None,
            lora_slots: Some(vec![row_slot]),
            real_batch: 1,
        })
    };
    let token = f32::from(TOKEN);
    for (row_slot, expected) in [
        (slot, [token + ADAPTER_SCALE * token, token]),
        (LORA_BASE_SLOT, [token, token]),
    ] {
        let replay = state
            .replay(&key, &step(row_slot)?, CudaDecodeGraphReplayInput::Host)?
            .expect("captured LoRA graph missing");
        device.synchronize()?;
        assert_eq!(replay.logits.to_vec2::<f32>()?, vec![expected.to_vec()]);
    }

    runtime.unload(ALIAS)?;
    assert!(adapter.upgrade().is_some());
    assert_eq!(state.lora_entries(), 1);
    assert!(changed.notified().now_or_never().is_some());
    state.observe_adapter_epoch(runtime.resident_epoch());
    assert_eq!(state.lora_entries(), 0);
    assert!(adapter.upgrade().is_none());
    Ok(())
}
