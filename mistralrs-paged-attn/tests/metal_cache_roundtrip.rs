#![cfg(all(feature = "metal", target_os = "macos"))]
#![allow(clippy::cast_possible_wrap, clippy::cast_precision_loss)]

use candle_core::{DType, Device, Result, Tensor};
use float8::F8E4M3;
use mistralrs_paged_attn::{gather_kv_cache, reshape_and_cache, METAL_PAGED_CACHE_VECTOR_BYTES};

const KEY_SCALE: f32 = 4.0;
const VALUE_SCALE: f32 = 8.0;
const NUM_BLOCKS: usize = 3;
const BLOCK_SIZE: usize = 4;
const BLOCK_TABLE: [usize; 2] = [2, 0];
const TOKENS: usize = 6;
const HEADS: usize = 2;
const HEAD_DIM: usize = 32;

// Exact in every KV dtype, and beyond the FP8 range unless scaled.
fn values(multiplier: usize) -> Vec<f32> {
    (0..TOKENS * HEADS * HEAD_DIM)
        .map(|i| ((i * multiplier % 101) as f32 - 50.0) * 20.0)
        .collect()
}

fn stored(values: &[f32], scale: Option<f32>) -> Vec<f32> {
    values
        .iter()
        .map(|&v| scale.map_or(v, |s| F8E4M3::from_f32(v / s).to_f32()))
        .collect()
}

fn flat(tensor: &Tensor) -> Result<Vec<f32>> {
    tensor.to_dtype(DType::F32)?.flatten_all()?.to_vec1()
}

fn check_roundtrip(kv_dtype: DType, cache_dtype: DType, hnd: bool) -> Result<()> {
    let device = Device::new_metal(0)?;
    let fp8 = cache_dtype == DType::F8E4M3;
    let x = METAL_PAGED_CACHE_VECTOR_BYTES / cache_dtype.size_in_bytes();
    let (key_shape, value_shape) = if hnd {
        let shape = vec![NUM_BLOCKS, HEADS, BLOCK_SIZE, HEAD_DIM];
        (shape.clone(), shape)
    } else {
        (
            vec![NUM_BLOCKS, HEADS, HEAD_DIM / x, BLOCK_SIZE, x],
            vec![NUM_BLOCKS, HEADS, HEAD_DIM, BLOCK_SIZE],
        )
    };
    let key_cache = Tensor::zeros(key_shape, cache_dtype, &Device::Cpu)?.to_device(&device)?;
    let value_cache = Tensor::zeros(value_shape, cache_dtype, &Device::Cpu)?.to_device(&device)?;

    let (keys, vals) = (values(37), values(53));
    let input = |data: &[f32]| {
        Tensor::from_slice(data, (TOKENS, HEADS, HEAD_DIM), &device)?.to_dtype(kv_dtype)
    };
    let slots: Vec<i64> = (0..TOKENS)
        .map(|t| (BLOCK_TABLE[t / BLOCK_SIZE] * BLOCK_SIZE + t % BLOCK_SIZE) as i64)
        .collect();
    let slots = Tensor::new(slots, &device)?;
    let table = Tensor::new(&[BLOCK_TABLE.map(|b| b as u32)], &device)?;
    let lengths = Tensor::new(&[0u32, TOKENS as u32], &device)?;
    let scale = |s: f32| fp8.then(|| Tensor::new(&[s], &device)).transpose();
    let gather = |ks: f32, vs: f32| -> Result<(Vec<f32>, Vec<f32>)> {
        let (ks, vs) = (scale(ks)?, scale(vs)?);
        let (k, v) = gather_kv_cache(
            &key_cache,
            &value_cache,
            ks.as_ref(),
            vs.as_ref(),
            &table,
            &lengths,
            TOKENS,
            kv_dtype,
        )?;
        Ok((flat(&k)?, flat(&v)?))
    };

    reshape_and_cache(
        &input(&keys)?,
        &input(&vals)?,
        scale(KEY_SCALE)?.as_ref(),
        scale(VALUE_SCALE)?.as_ref(),
        &key_cache,
        &value_cache,
        &slots,
    )?;

    let context = format!("kv={kv_dtype:?} cache={cache_dtype:?} hnd={hnd}");
    let stored_keys = stored(&keys, fp8.then_some(KEY_SCALE));
    let stored_vals = stored(&vals, fp8.then_some(VALUE_SCALE));
    // Unit scales expose what was written, so a scale dropped on both sides cannot cancel out.
    let (k, v) = gather(1.0, 1.0)?;
    assert_eq!(k, stored_keys, "stored keys, {context}");
    assert_eq!(v, stored_vals, "stored values, {context}");

    if fp8 {
        let rescale = |data: &[f32], s: f32| data.iter().map(|v| v * s).collect::<Vec<_>>();
        let (k, v) = gather(KEY_SCALE, VALUE_SCALE)?;
        assert_eq!(k, rescale(&stored_keys, KEY_SCALE), "keys, {context}");
        assert_eq!(v, rescale(&stored_vals, VALUE_SCALE), "values, {context}");
    }
    Ok(())
}

#[test]
fn fp8_cache_roundtrip_applies_scales() -> Result<()> {
    for kv_dtype in [DType::F32, DType::F16, DType::BF16] {
        for hnd in [false, true] {
            check_roundtrip(kv_dtype, DType::F8E4M3, hnd)?;
        }
    }
    Ok(())
}

#[test]
fn unscaled_cache_roundtrip_is_exact() -> Result<()> {
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        for hnd in [false, true] {
            check_roundtrip(dtype, dtype, hnd)?;
        }
    }
    Ok(())
}
