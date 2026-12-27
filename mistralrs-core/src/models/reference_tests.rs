//! Tiny models checked against Transformers. Regenerate with scripts/generate_transformers_reference.py.
use std::{collections::HashMap, path::PathBuf, sync::Arc};

use anyhow::Result;
use candle_core::{DType, Device, Tensor};

use crate::{
    device_map::DummyDeviceMapper,
    kv_cache::cpu_kv_f16,
    paged_attention::AttentionImplementation,
    pipeline::{
        text_models_inputs_processor::FlashParams, ModelForwardContext, NormalLoadingMetadata,
        NormalModel, RecurrentBatchKind, RecurrentMetadata,
    },
    NormalLoaderType,
};

const F32_TOLERANCE: f32 = 1e-4;
// Share of the largest logit. The CPU KV cache is f16 where the hardware is fast at it.
const F16_CACHE_TOLERANCE: f32 = 5e-3;
const PAD_TOKEN: u32 = 0;

struct Case {
    prompt_len: usize,
    // The prompt followed by the tokens Transformers picked greedily.
    tokens: Vec<u32>,
    // One row per token.
    logits: Tensor,
}

struct Fixture {
    dir: PathBuf,
    loader: NormalLoaderType,
    cases: Vec<Case>,
    tolerance: f32,
}

impl Fixture {
    fn open(name: &str) -> Result<Self> {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/transformers")
            .join(name);
        let config: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
        let architecture = config["architectures"][0].as_str().expect("architecture");
        let loader = NormalLoaderType::from_causal_lm_name(architecture)?;
        let tensors =
            candle_core::safetensors::load(dir.join("reference.safetensors"), &Device::Cpu)?;
        let mut cases = Vec::new();
        while let Some(prompt) = tensors.get(&format!("{}.prompt", cases.len())) {
            let index = cases.len();
            cases.push(Case {
                prompt_len: prompt.dim(0)?,
                tokens: tensors[&format!("{index}.tokens")]
                    .to_dtype(DType::U32)?
                    .to_vec1()?,
                logits: tensors[&format!("{index}.logits")].clone(),
            });
        }
        assert!(!cases.is_empty());
        let mut largest = 0f32;
        for case in &cases {
            largest = largest.max(case.logits.abs()?.max_all()?.to_scalar()?);
        }
        let tolerance = if cpu_kv_f16() {
            F16_CACHE_TOLERANCE * largest
        } else {
            F32_TOLERANCE
        };
        Ok(Self {
            dir,
            loader,
            cases,
            tolerance,
        })
    }

    // The KV cache lives in the model, so every run needs a new one.
    fn model(&self) -> Result<Box<dyn NormalModel + Send + Sync>> {
        let config = std::fs::read_to_string(self.dir.join("config.json"))?;
        let weights = [self.dir.join("model.safetensors")];
        let vb = unsafe {
            mistralrs_quant::ShardedSafeTensors::sharded(
                &weights,
                DType::F32,
                &Device::Cpu,
                None,
                Arc::new(|_| true),
            )?
        };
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
        self.loader
            .loader()
            .load(&config, vb, metadata, AttentionImplementation::Eager)
    }

    fn assert_matches_transformers(&self) -> Result<()> {
        self.check_split("all at once", |tokens| vec![tokens])?;
        self.check_split("one token at a time", |tokens| vec![1; tokens])?;
        self.check_split("uneven chunks", |tokens| {
            let first = tokens / 3;
            vec![first, 1, tokens - first - 1]
        })?;
        self.check_greedy()?;
        self.check_batched_decode()?;
        self.check_padded_prefill()
    }

    fn assert_close(&self, actual: &Tensor, expected: &Tensor, name: &str) -> Result<()> {
        assert_eq!(actual.dims(), expected.dims(), "{name}");
        let error = (actual - expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(
            error < self.tolerance,
            "{name}: max logit difference {error}"
        );
        Ok(())
    }

    fn check_split(&self, name: &str, split: fn(usize) -> Vec<usize>) -> Result<()> {
        for (index, case) in self.cases.iter().enumerate() {
            let model = self.model()?;
            let mut offset = 0;
            for len in split(case.tokens.len()) {
                let end = offset + len;
                let logits = forward(&*model, &[&case.tokens[offset..end]], offset, &[(0, len)])?;
                let expected = case.logits.narrow(0, offset, len)?;
                self.assert_close(&logits.squeeze(0)?, &expected, &format!("{name}, {index}"))?;
                offset = end;
            }
            assert_eq!(offset, case.tokens.len());
        }
        Ok(())
    }

    fn check_greedy(&self) -> Result<()> {
        for (index, case) in self.cases.iter().enumerate() {
            let model = self.model()?;
            let mut tokens = case.tokens[..case.prompt_len].to_vec();
            let mut offset = 0;
            while tokens.len() < case.tokens.len() {
                let input = &tokens[offset..];
                let last = (input.len() - 1, 1);
                let logits = forward(&*model, &[input], offset, &[last])?;
                offset = tokens.len();
                tokens.push(logits.flatten_all()?.argmax(0)?.to_scalar()?);
            }
            assert_eq!(tokens, case.tokens, "greedy, {index}");
        }
        Ok(())
    }

    fn check_batched_decode(&self) -> Result<()> {
        let mut groups = HashMap::<usize, Vec<&Case>>::new();
        for case in &self.cases {
            groups.entry(case.prompt_len).or_default().push(case);
        }
        groups.retain(|_, cases| cases.len() > 1);
        assert!(!groups.is_empty());
        for (prompt_len, cases) in groups {
            let model = self.model()?;
            let mut offset = 0;
            let decode_steps = cases[0].tokens.len() - prompt_len;
            for len in std::iter::once(prompt_len).chain(std::iter::repeat_n(1, decode_steps)) {
                let rows = cases
                    .iter()
                    .map(|case| &case.tokens[offset..offset + len])
                    .collect::<Vec<_>>();
                let logits = forward(&*model, &rows, offset, &vec![(0, len); rows.len()])?;
                for (row, case) in cases.iter().enumerate() {
                    let expected = case.logits.narrow(0, offset, len)?;
                    self.assert_close(&logits.get(row)?, &expected, &format!("batch row {row}"))?;
                }
                offset += len;
            }
        }
        Ok(())
    }

    fn check_padded_prefill(&self) -> Result<()> {
        let width = self.cases.iter().map(|case| case.tokens.len()).max();
        let width = width.expect("cases");
        let padded = self
            .cases
            .iter()
            .map(|case| {
                let mut tokens = case.tokens.clone();
                tokens.resize(width, PAD_TOKEN);
                tokens
            })
            .collect::<Vec<_>>();
        let rows = padded.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let last = self
            .cases
            .iter()
            .map(|case| (case.tokens.len() - 1, 1))
            .collect::<Vec<_>>();
        let logits = forward(&*self.model()?, &rows, 0, &last)?;
        for (row, case) in self.cases.iter().enumerate() {
            let expected = case.logits.narrow(0, case.tokens.len() - 1, 1)?;
            self.assert_close(&logits.get(row)?, &expected, &format!("padded row {row}"))?;
        }
        Ok(())
    }
}

fn forward(
    model: &dyn NormalModel,
    rows: &[&[u32]],
    offset: usize,
    context_lens: &[(usize, usize)],
) -> Result<Tensor> {
    let input = Tensor::new(rows.to_vec(), &Device::Cpu)?;
    let offsets = vec![offset; rows.len()];
    let positions = vec![offset + rows[0].len(); rows.len()];
    let flash_params = FlashParams::empty(true);
    let kind = if offset == 0 || rows[0].len() > 1 {
        RecurrentBatchKind::Prefill
    } else {
        RecurrentBatchKind::Decode
    };
    let mut ctx = ModelForwardContext::new(&offsets, context_lens, &positions, None, &flash_params)
        .with_recurrent_batch_kind(kind)
        .with_recurrent_metadata(recurrent_metadata(model, rows.len(), offset == 0, kind)?);
    Ok(model.forward(&input, &mut ctx)?)
}

// Hybrid models keep convolution and state space states in slots that the pipeline normally hands out.
fn recurrent_metadata(
    model: &dyn NormalModel,
    batch: usize,
    new_sequences: bool,
    kind: RecurrentBatchKind,
) -> Result<Option<RecurrentMetadata>> {
    if !model.cache().is_hybrid() {
        return Ok(None);
    }
    let mut cache = model.cache().hybrid();
    if new_sequences {
        let slots = (0..batch)
            .map(|sequence| Ok(u32::try_from(cache.allocate_seq(sequence)?)?))
            .collect::<Result<Vec<_>>>()?;
        let indices = Tensor::new(slots.as_slice(), &Device::Cpu)?;
        cache.set_state_indices_with_host(Some(indices), Some(slots))?;
    }
    let host = cache.state_indices_host().map(ToOwned::to_owned);
    let indices = cache.state_indices().cloned();
    Ok(indices.map(|indices| RecurrentMetadata::new(kind, indices, host)))
}

macro_rules! matches_transformers {
    ($($name:ident),* $(,)?) => {
        $(
            #[test]
            fn $name() -> Result<()> {
                Fixture::open(stringify!($name))?.assert_matches_transformers()
            }
        )*
    };
}

matches_transformers!(
    llama3,
    mistral,
    mistral_sliding,
    gemma,
    gemma2,
    mixtral,
    phi2,
    phi3,
    phi3_longrope,
    phi3_5_moe,
    qwen2,
    starcoder2,
    deepseek_v2,
    deepseek_v3,
    qwen3,
    qwen3_moe,
    glm4,
    glm4_moe,
    glm4_moe_lite,
    smollm3,
    hunyuan_dense,
    qwen3_next,
    qwen3_5,
    granite_hybrid,
    granite_hybrid_moe,
    lfm2,
    lfm2_moe,
    lfm3,
);
