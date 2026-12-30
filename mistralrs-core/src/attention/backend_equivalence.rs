use super::{backends::naive_sdpa, AttentionMask, FlashParams, Sdpa, SdpaParams};
use candle_core::{DType, Device, Result, Tensor};

const HEAD_DIM: usize = 64;
const KV_HEADS: usize = 2;
const GROUPS: usize = 2;
const LENGTH: usize = 9;
const F32_TOLERANCE: f32 = 3e-4;
#[cfg(feature = "metal")]
const F16_TOLERANCE: f32 = 1e-3;

fn inputs(heads: usize, factor: usize) -> Result<Tensor> {
    let values = (0..heads * LENGTH * HEAD_DIM)
        .map(|i| ((i * factor) as f32).sin() * 0.5)
        .collect::<Vec<_>>();
    Tensor::from_vec(values, (1, heads, LENGTH, HEAD_DIM), &Device::Cpu)
}

fn params(groups: usize, window: Option<usize>) -> SdpaParams {
    SdpaParams {
        n_kv_groups: groups,
        softcap: None,
        softmax_scale: (HEAD_DIM as f32).sqrt().recip(),
        sliding_window: window,
        sinks: None,
    }
}

// Give the unmasked CPU implementation only the visible keys, with one KV head per query head.
fn visible_prefixes(q: &Tensor, k: &Tensor, v: &Tensor, window: Option<usize>) -> Result<Tensor> {
    let heads = (0..KV_HEADS as u32)
        .flat_map(|head| std::iter::repeat_n(head, GROUPS))
        .collect::<Vec<_>>();
    let heads = Tensor::new(heads.as_slice(), &Device::Cpu)?;
    let k = k.index_select(&heads, 1)?;
    let v = v.index_select(&heads, 1)?;
    let mut rows = Vec::new();
    for end in 1..=LENGTH {
        let len = end.min(window.unwrap_or(LENGTH));
        rows.push(naive_sdpa(
            &q.narrow(2, end - 1, 1)?.contiguous()?,
            &k.narrow(2, end - len, len)?.contiguous()?,
            &v.narrow(2, end - len, len)?.contiguous()?,
            None,
            &params(1, None),
        )?);
    }
    Tensor::cat(&rows, 2)
}

fn check(device: &Device, dtype: DType, tolerance: f32) -> Result<()> {
    let q = inputs(KV_HEADS * GROUPS, 1)?;
    let k = inputs(KV_HEADS, 3)?;
    let v = inputs(KV_HEADS, 7)?;
    let queries = q.to_dtype(dtype)?.to_device(device)?;
    let keys = k.to_dtype(dtype)?.to_device(device)?;
    let values = v.to_dtype(dtype)?.to_device(device)?;
    for window in [None, Some(3)] {
        let expected = visible_prefixes(&q, &k, &v, window)?;
        for len in [LENGTH, 3, 1] {
            let start = LENGTH - len;
            // CUDA flash kernels do not take f32, so supply the eager path with its mask.
            let mask = if device.is_cuda() {
                super::eager_attention_mask(len, LENGTH, true, window, q.dtype(), device)?
                    .map_or(AttentionMask::None, AttentionMask::Custom)
            } else {
                AttentionMask::CausalFlash
            };
            let actual = Sdpa
                .run_attention(
                    &queries.narrow(2, start, len)?,
                    &keys,
                    &values,
                    &mask,
                    Some(&FlashParams::empty(true)),
                    &params(GROUPS, window),
                )?
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?;
            let wanted = expected.narrow(2, start, len)?;
            assert_eq!(actual.dims(), wanted.dims());
            let errors = (actual - wanted)?.abs()?.flatten_all()?.to_vec1::<f32>()?;
            for (index, error) in errors.into_iter().enumerate() {
                assert!(
                    error <= tolerance,
                    "{device:?}, {dtype:?}, window={window:?}, query_len={len}, index={index}, error={error}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn cpu_grouped_attention_matches_visible_prefixes() -> Result<()> {
    check(&Device::Cpu, DType::F32, F32_TOLERANCE)
}

#[cfg(feature = "metal")]
#[test]
fn metal_grouped_attention_matches_visible_prefixes() -> Result<()> {
    let device = Device::new_metal(0)?;
    check(&device, DType::F32, F32_TOLERANCE)?;
    check(&device, DType::F16, F16_TOLERANCE)
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_grouped_attention_matches_visible_prefixes() -> Result<()> {
    check(&Device::new_cuda(0)?, DType::F32, F32_TOLERANCE)
}
