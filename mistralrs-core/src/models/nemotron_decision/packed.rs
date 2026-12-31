use super::prompt::Question;
use crate::attention::{Sdpa, SdpaParams};
use candle_core::{Result, Tensor};

pub(super) struct Read {
    pub ids: Vec<u32>,
    pub positions: Vec<u32>,
    pub marks: Vec<u32>,
    state: usize,
    packed: bool,
}

impl Read {
    pub fn new(state: &[u32], questions: &[Question<'_>], packed: bool) -> anyhow::Result<Self> {
        let mut ids = state.to_vec();
        let prefix = u32::try_from(state.len())?;
        let mut positions = (0..prefix).collect::<Vec<_>>();
        let mut marks = Vec::new();
        for question in questions {
            ids.extend_from_slice(&question.ids);
            positions.extend(prefix..u32::try_from(state.len() + question.ids.len())?);
            marks.push(u32::try_from(ids.len())? - 1);
        }
        Ok(Self {
            ids,
            positions,
            marks,
            state: state.len(),
            packed,
        })
    }

    pub fn attention(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        params: &SdpaParams,
    ) -> Result<Tensor> {
        let attend = |q: &Tensor, k: &Tensor, v: &Tensor| {
            Sdpa.run_attention_noflash(q, k, v, None, params, false)
        };
        if !self.packed {
            return attend(q, k, v);
        }
        // Separate rectangles keep the shared state blind to questions without a quadratic mask.
        let prefix = |t: &Tensor| t.narrow(2, 0, self.state);
        let mut parts = vec![attend(&prefix(q)?, &prefix(k)?, &prefix(v)?)?];
        let mut start = self.state;
        for &mark in &self.marks {
            let end = mark as usize + 1;
            let block = |t: &Tensor| t.narrow(2, start, end - start);
            let visible = |t: &Tensor| Tensor::cat(&[prefix(t)?, block(t)?], 2);
            parts.push(attend(&block(q)?, &visible(k)?, &visible(v)?)?);
            start = end;
        }
        Tensor::cat(&parts, 2)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::cast_precision_loss)]
    use super::*;
    use crate::decision::DecisionQuestion;
    use candle_core::{DType, Device};

    const WIDTH: usize = 128;
    const GROUPS: usize = 4;
    const TOLERANCE: f32 = 0.002;

    fn check_layout(device: &Device, dtype: DType) -> Result<()> {
        let source = DecisionQuestion::Noul {
            instructions: "test".into(),
            criteria: None,
        };
        let question = |len| Question {
            name: "q",
            source: &source,
            ids: vec![0; len],
            candidates: vec![1, 2],
            temperature: 1.,
        };
        let mut read = Read::new(&[0; 11], &[question(13), question(9)], true).unwrap();
        assert_eq!(read.marks, [23, 32]);
        assert_eq!(&read.positions[24..], &(11..20).collect::<Vec<_>>());
        let n = read.ids.len();
        let tensor = |heads: usize, step: usize| {
            let data = (0..n * heads * WIDTH)
                .map(|i| ((i * step) as f32).sin())
                .collect::<Vec<_>>();
            Tensor::from_vec(data, (1, heads, n, WIDTH), &Device::Cpu)
        };
        let (q, k, v) = (tensor(GROUPS, 1)?, tensor(1, 3)?, tensor(1, 7)?);
        let params = SdpaParams {
            n_kv_groups: GROUPS,
            softcap: None,
            softmax_scale: (WIDTH as f32).sqrt().recip(),
            sliding_window: None,
            sinks: None,
        };
        let cast = |x: &Tensor| x.to_device(device)?.to_dtype(dtype);
        let (qd, kd, vd) = (cast(&q)?, cast(&k)?, cast(&v)?);
        for packed in [true, false] {
            let mask = (0..n * n)
                .map(|i| {
                    let (row, col) = (i / n, i % n);
                    if !packed || col < 11 || (row >= 11 && (row < 24) == (col < 24)) {
                        0f32
                    } else {
                        f32::NEG_INFINITY
                    }
                })
                .collect::<Vec<_>>();
            let mask = Tensor::from_vec(mask, (1, 1, n, n), &Device::Cpu)?;
            let expected = Sdpa.run_attention_noflash(&q, &k, &v, Some(&mask), &params, false)?;
            read.packed = packed;
            let actual = read
                .attention(&qd, &kd, &vd, &params)?
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?;
            let error = (expected - actual)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(error < TOLERANCE, "attention error {error}");
        }
        Ok(())
    }
    #[test]
    fn dense_reference() -> Result<()> {
        check_layout(&Device::Cpu, DType::F32)
    }
    #[cfg(feature = "metal")]
    #[test]
    fn metal_dense_reference() -> Result<()> {
        check_layout(&Device::new_metal(0)?, DType::F16)
    }
}

#[cfg(test)]
mod external_conformance {
    use super::*;
    use crate::{
        device_map::DummyDeviceMapper, layers::Activation, models::mistral,
        paged_attention::AttentionImplementation, pipeline::NormalLoadingMetadata,
    };
    use candle_core::{safetensors::load_buffer, DType, Device};
    use mistralrs_quant::ShardedSafeTensors;
    use std::sync::Arc;

    const FIXTURE: &[u8] = include_bytes!("../../../tests/fixtures/nemotron.safetensors");
    const LENGTH: u32 = 11;
    const STATE: usize = 4;
    const SPLIT: u32 = 7;
    const TOLERANCE: f32 = 3e-5;

    #[test]
    fn transformers_logits() -> Result<()> {
        let device = Device::Cpu;
        let data = load_buffer(FIXTURE, &device)?;
        let cfg = mistral::Config {
            hidden_act: Activation::Silu,
            vocab_size: 16,
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 2,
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
            real_device: device,
            multi_progress: Arc::new(indicatif::MultiProgress::new()),
            matformer_slicing_config: None,
            rope_pairing: None,
        };
        let model = mistral::Model::new(&cfg, vb, true, metadata, AttentionImplementation::Eager)?;
        for packed in [false, true, false] {
            let mut read = Read {
                ids: (0..LENGTH).collect(),
                positions: (0..LENGTH).collect(),
                marks: vec![LENGTH - 1],
                state: STATE,
                packed,
            };
            if packed {
                read.marks.insert(0, SPLIT - 1);
                for pos in &mut read.positions[SPLIT as usize..] {
                    *pos -= SPLIT - u32::try_from(STATE).unwrap();
                }
            }
            let logits =
                model.decision_logits(&read.ids, &read.positions, &read.marks, |q, k, v, p| {
                    read.attention(q, k, v, p)
                })?;
            let expected = &data[if packed { "packed" } else { "single" }];
            let error = (logits - expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(error < TOLERANCE, "logit error {error}");
        }
        Ok(())
    }
}
