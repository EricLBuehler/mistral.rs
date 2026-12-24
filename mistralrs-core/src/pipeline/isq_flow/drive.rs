//! The offline calibration driver: tokenize a calibration file and drive text chunks
//! through any pipeline's model via [`CalibrationDrive`], collecting per-layer statistics.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;

use anyhow::Result;
use candle_core::{Device, Tensor};
use mistralrs_quant::{QuantMethod, TrackedModule};
use tokenizers::Tokenizer;
use tracing::info;

use crate::kv_cache::HybridCache;

use super::super::isq::load_imatrix_map;
use super::super::text_models_inputs_processor::{make_prompt_chunk, InputMetadata};
use super::super::{
    EitherCache, EmbeddingModel, ModelForwardContext, MultimodalModel, NormalModel,
    RecurrentBatchKind, RecurrentMetadata,
};
use super::harvest_imatrix;

struct CalibrationRecurrentLease<'a> {
    cache: &'a Mutex<HybridCache>,
    slots: Vec<(usize, usize)>,
}

impl Drop for CalibrationRecurrentLease<'_> {
    fn drop(&mut self) {
        let mut hybrid_cache = self.cache.lock().unwrap();
        for &(seq_id, slot_idx) in &self.slots {
            let _ = hybrid_cache.release_seq(seq_id, slot_idx);
        }
    }
}

fn calibration_recurrent_lease<'a>(
    cache: &'a EitherCache,
    inputs: &InputMetadata,
    input: &Tensor,
) -> candle_core::Result<(
    Option<RecurrentMetadata>,
    Option<CalibrationRecurrentLease<'a>>,
)> {
    let EitherCache::Hybrid(hybrid) = cache else {
        return Ok((None, None));
    };
    let seq_count = if inputs.flash_meta.packed && !inputs.context_lens.is_empty() {
        inputs.context_lens.len()
    } else {
        input.dim(0)?
    };
    if seq_count == 0 {
        return Ok((None, None));
    }
    let mut lease = CalibrationRecurrentLease {
        cache: hybrid,
        slots: Vec::with_capacity(seq_count),
    };
    let metadata = {
        let mut hybrid_cache = hybrid.lock().unwrap();
        if hybrid_cache.recurrent_capacity() == 0 {
            return Ok((None, None));
        }
        for seq_id in 0..seq_count {
            let slot_idx = hybrid_cache.allocate_seq(seq_id)?;
            lease.slots.push((seq_id, slot_idx));
        }
        hybrid_cache.install_sequence_state_indices(&lease.slots)?;
        let state_indices_host = hybrid_cache.state_indices_host().map(ToOwned::to_owned);
        hybrid_cache.state_indices().cloned().map(|state_indices| {
            RecurrentMetadata::new(
                RecurrentBatchKind::Prefill,
                state_indices,
                state_indices_host,
            )
        })
    };
    Ok((metadata, Some(lease)))
}

pub(crate) trait CalibrationDrive {
    fn calibration_forward(&self, inputs: &InputMetadata) -> candle_core::Result<()>;
    fn reset_cache(&self) -> candle_core::Result<()> {
        Ok(())
    }
    fn sliding_window(&self) -> Option<usize> {
        None
    }
}

pub(crate) struct NormalCalibrationDrive<'a>(pub &'a dyn NormalModel);

impl CalibrationDrive for NormalCalibrationDrive<'_> {
    fn calibration_forward(&self, inputs: &InputMetadata) -> candle_core::Result<()> {
        let input = inputs.input.to_device(self.0.device())?;
        let (recurrent_metadata, _recurrent_lease) =
            calibration_recurrent_lease(self.0.cache(), inputs, &input)?;
        let mut ctx = ModelForwardContext::new(
            &inputs.positions,
            &inputs.context_lens,
            &inputs.position_ids,
            None,
            &inputs.flash_meta,
        )
        .with_recurrent_batch_kind(RecurrentBatchKind::Prefill)
        .with_recurrent_metadata(recurrent_metadata);
        self.0.forward(&input, &mut ctx)?;
        Ok(())
    }

    fn reset_cache(&self) -> candle_core::Result<()> {
        reset_either_cache(self.0.cache())
    }

    fn sliding_window(&self) -> Option<usize> {
        self.0.config().sliding_window
    }
}

pub(crate) struct MultimodalCalibrationDrive<'a>(pub &'a dyn MultimodalModel);

impl CalibrationDrive for MultimodalCalibrationDrive<'_> {
    fn calibration_forward(&self, inputs: &InputMetadata) -> candle_core::Result<()> {
        let input = inputs.input.to_device(self.0.device())?;
        let (recurrent_metadata, _recurrent_lease) =
            calibration_recurrent_lease(self.0.cache(), inputs, &input)?;
        let mut ctx = ModelForwardContext::new(
            &inputs.positions,
            &inputs.context_lens,
            &inputs.position_ids,
            None,
            &inputs.flash_meta,
        )
        .with_recurrent_batch_kind(RecurrentBatchKind::Prefill)
        .with_recurrent_metadata(recurrent_metadata);
        // Text-only drive: the vision tower sees no calibration data, so its
        // layers quantize without imatrix weights.
        let args = self.0.default_model_specific_args(&input);
        self.0.forward(&input, None, args, &mut ctx)?;
        Ok(())
    }

    fn reset_cache(&self) -> candle_core::Result<()> {
        reset_either_cache(self.0.cache())
    }

    fn sliding_window(&self) -> Option<usize> {
        self.0.config().sliding_window
    }
}

pub(crate) struct EmbeddingCalibrationDrive<'a>(pub &'a dyn EmbeddingModel);

impl CalibrationDrive for EmbeddingCalibrationDrive<'_> {
    fn calibration_forward(&self, inputs: &InputMetadata) -> candle_core::Result<()> {
        let input = inputs.input.to_device(self.0.device())?;
        self.0.forward(&input, &inputs.flash_meta)?;
        Ok(())
    }
}

fn reset_either_cache(cache: &EitherCache) -> candle_core::Result<()> {
    match cache {
        EitherCache::Full(full) => {
            for layer in &mut *full.lock() {
                *layer = None
            }
        }
        EitherCache::Normal(normal) => {
            for layer in &mut *normal.lock().unwrap().0 {
                layer.reset();
            }
        }
        EitherCache::Hybrid(hybrid) => {
            hybrid.lock().unwrap().reset()?;
        }
    }
    Ok(())
}

pub(crate) struct CalibrationCtx<'a> {
    pub tokenizer: &'a Tokenizer,
    pub bos_tok_id: Option<u32>,
    pub load_device: &'a Device,
    pub mapper: Option<&'a dyn crate::device_map::DeviceMapper>,
}

const CALIBRATION_CHUNK_SIZE: usize = 1024;

/// Produce the per-layer imatrix map: collect via calibration forwards, or load from a file.
pub(crate) fn resolve_imatrix_map(
    drive: &dyn CalibrationDrive,
    modules: &[TrackedModule],
    imatrix_path: Option<&PathBuf>,
    calibration_file: Option<&PathBuf>,
    ctx: &CalibrationCtx<'_>,
) -> Result<HashMap<String, Vec<f32>>> {
    if let Some(calibration_file) = calibration_file {
        let calibration_data = std::fs::read_to_string(calibration_file)?;
        // Tokenize without bos; it is inserted per chunk below
        let tokens = ctx
            .tokenizer
            .encode_fast(calibration_data, false)
            .map_err(anyhow::Error::msg)?
            .get_ids()
            .to_vec();
        info!(
            "Collecting imatrix from calibration file `{}` of {} tokens.",
            calibration_file.display(),
            tokens.len()
        );

        for module in modules {
            module.ct.begin_track_stats()?;
        }

        let n_chunks = tokens.len().div_ceil(CALIBRATION_CHUNK_SIZE);
        let collect_start = std::time::Instant::now();
        for (i, chunk) in tokens.chunks(CALIBRATION_CHUNK_SIZE).enumerate() {
            let mut chunk = chunk.to_vec();
            if let Some(bos_tok_id) = ctx.bos_tok_id {
                chunk.insert(0, bos_tok_id);
            }
            let chunk_len = chunk.len();

            let chunk_start = std::time::Instant::now();
            let inputs = make_prompt_chunk(
                0,
                vec![&chunk],
                &[0],
                ctx.load_device,
                None,
                false,
                None,
                ctx.mapper,
                None,
                drive.sliding_window(),
                false,
            )?;
            drive.calibration_forward(&inputs)?;
            drive.reset_cache()?;

            info!(
                "Processed chunk {}/{n_chunks} ({chunk_len} tokens), {:.2}s",
                i + 1,
                chunk_start.elapsed().as_secs_f32()
            );
        }
        ctx.load_device.synchronize()?;
        info!(
            "Finished collecting imatrix in {:.2}s",
            collect_start.elapsed().as_secs_f32()
        );

        harvest_imatrix(modules)
    } else if let Some(imatrix_path) = imatrix_path {
        load_imatrix_map(imatrix_path, modules)
    } else {
        unreachable!("wants_imatrix requires imatrix or calibration_file")
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use candle_core::{DType, Device, Shape};
    use candle_nn::var_builder::SimpleBackend;
    use mistralrs_quant::{ShardedSafeTensors, TensorShapes};

    use super::*;
    use crate::device_map::DummyDeviceMapper;
    use crate::paged_attention::AttentionImplementation;
    use crate::pipeline::NormalLoadingMetadata;
    use crate::vision_models::qwen3_5::{config::Config, Qwen3_5Model, Qwen3_5TextModel};

    fn loading_metadata(device: &Device) -> NormalLoadingMetadata {
        NormalLoadingMetadata {
            mapper: Box::new(DummyDeviceMapper {
                nm_device: device.clone(),
            }),
            loading_isq: false,
            real_device: device.clone(),
            multi_progress: Arc::new(indicatif::MultiProgress::new()),
            matformer_slicing_config: None,
            rope_pairing: None,
        }
    }

    fn tiny_qwen3_5_config() -> Config {
        serde_json::from_value(serde_json::json!({
            "image_token_id": 28,
            "video_token_id": 29,
            "vision_start_token_id": 30,
            "vision_end_token_id": 31,
            "tie_word_embeddings": true,
            "quantization_config": null,
            "vision_config": {
                "depth": 1,
                "hidden_size": 32,
                "out_hidden_size": 128,
                "intermediate_size": 64,
                "num_heads": 2,
                "patch_size": 2,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
                "num_position_embeddings": 16,
                "deepstack_visual_indexes": []
            },
            "text_config": {
                "head_dim": 64,
                "vocab_size": 32,
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 4,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "hidden_act": "silu",
                "max_position_embeddings": 64,
                "rms_norm_eps": 1e-6,
                "rope_parameters": { "mrope_section": [4, 2, 2] },
                "linear_key_head_dim": 16,
                "linear_value_head_dim": 16,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 2
            }
        }))
        .unwrap()
    }

    fn verify_drive_cycles(
        drive: &dyn CalibrationDrive,
        cache: &EitherCache,
        device: &Device,
    ) -> anyhow::Result<()> {
        for chunk in [&[1u32, 2, 3, 4][..], &[5u32, 6, 7][..]] {
            let inputs = make_prompt_chunk(
                0,
                vec![chunk],
                &[0],
                device,
                None,
                false,
                None,
                None,
                None,
                drive.sliding_window(),
                false,
            )?;
            drive.calibration_forward(&inputs)?;
            assert_eq!(cache.hybrid().recurrent_slots_used(), 0);
            drive.reset_cache()?;
            assert_eq!(cache.hybrid().recurrent_slots_used(), 0);
        }
        Ok(())
    }

    struct ZeroBackend;

    impl SimpleBackend for ZeroBackend {
        fn get(
            &self,
            s: Shape,
            _name: &str,
            _h: candle_nn::Init,
            dtype: DType,
            dev: &Device,
        ) -> candle_core::Result<Tensor> {
            Tensor::zeros(s, dtype, dev)
        }

        fn get_unchecked(
            &self,
            _name: &str,
            dtype: DType,
            dev: &Device,
        ) -> candle_core::Result<Tensor> {
            Tensor::zeros(1, dtype, dev)
        }

        fn contains_tensor(&self, _name: &str) -> bool {
            true
        }
    }

    impl TensorShapes for ZeroBackend {
        fn tensor_shapes(&self) -> HashMap<String, Vec<usize>> {
            HashMap::new()
        }
    }

    fn run_hybrid_calibration_on_device(device: &Device, dtype: DType) -> anyhow::Result<()> {
        let cfg = tiny_qwen3_5_config();
        let text_vb = ShardedSafeTensors::wrap(ZeroBackend, dtype, device.clone());
        let text_model = Qwen3_5TextModel::new(
            &cfg.text_config,
            text_vb,
            cfg.tie_word_embeddings,
            false,
            loading_metadata(device),
            AttentionImplementation::Eager,
        )?;
        verify_drive_cycles(
            &NormalCalibrationDrive(&text_model),
            text_model.cache(),
            device,
        )?;

        let mm_vb = ShardedSafeTensors::wrap(ZeroBackend, dtype, device.clone());
        let mm_model = Qwen3_5Model::new(
            &cfg,
            mm_vb,
            false,
            loading_metadata(device),
            AttentionImplementation::Eager,
        )?;
        verify_drive_cycles(
            &MultimodalCalibrationDrive(&mm_model),
            mm_model.cache(),
            device,
        )?;
        Ok(())
    }

    #[test]
    fn hybrid_calibration_drives_attach_recurrent_metadata_and_reset() -> anyhow::Result<()> {
        run_hybrid_calibration_on_device(&Device::Cpu, DType::F32)
    }

    #[cfg(feature = "metal")]
    #[test]
    #[ignore = "requires a Metal device"]
    fn metal_hybrid_calibration_drives_attach_recurrent_metadata_and_reset() -> anyhow::Result<()> {
        let device = Device::new_metal(0)?;
        run_hybrid_calibration_on_device(&device, DType::BF16)
    }
}
