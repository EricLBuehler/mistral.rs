use candle_core::{DType, Device, Result, Tensor};
use half::{bf16, f16};
use rayon::prelude::*;

use crate::relative_attention::{
    PagedKvLayout, PagedPrefillAttention, PagedPrefillPlan, PagedPrefillSequence,
};

// One rounding of the probabilities and one of the output, each to 8 (bf16) or 11 (f16) mantissa bits.
const BF16_MAX_ABS_ERROR: f32 = 2e-2;
const F16_MAX_ABS_ERROR: f32 = 3e-3;
const F32_MAX_ABS_ERROR: f32 = 1e-4;
const MIN_COSINE: f64 = 0.9999;
const SCALE: f32 = 0.11;
const SHUFFLE_PRIMES: [usize; 4] = [7, 11, 13, 17];

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / (1u64 << 23) as f32 - 1.0
    }

    fn vec(&mut self, len: usize, dtype: DType) -> Vec<f32> {
        (0..len).map(|_| round(self.next(), dtype)).collect()
    }
}

fn round(value: f32, dtype: DType) -> f32 {
    match dtype {
        DType::BF16 => bf16::from_f32(value).to_f32(),
        DType::F16 => f16::from_f32(value).to_f32(),
        _ => value,
    }
}

#[derive(Clone, Copy)]
pub struct Geometry {
    pub dtype: DType,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub block_size: usize,
    pub layout: PagedKvLayout,
    pub window: Option<usize>,
    pub extent: usize,
    pub sinks: bool,
}

impl Geometry {
    fn key_chunk(&self) -> usize {
        match self.layout {
            PagedKvLayout::Standard => PagedKvLayout::standard_key_chunk(self.dtype),
            PagedKvLayout::Hnd => self.head_dim,
        }
    }

    fn cache_dims(&self, blocks: usize) -> (Vec<usize>, Vec<usize>) {
        let x = self.key_chunk();
        match self.layout {
            PagedKvLayout::Standard => (
                vec![blocks, self.kv_heads, self.head_dim / x, self.block_size, x],
                vec![blocks, self.kv_heads, self.head_dim, self.block_size],
            ),
            PagedKvLayout::Hnd => {
                let dims = vec![blocks, self.kv_heads, self.block_size, self.head_dim];
                (dims.clone(), dims)
            }
        }
    }

    // Offsets of one (block, kv head, slot, dim) element in the key and value caches.
    fn offsets(&self, block: usize, kv_head: usize, slot: usize, dim: usize) -> (usize, usize) {
        let head = block * self.kv_heads + kv_head;
        let x = self.key_chunk();
        match self.layout {
            PagedKvLayout::Standard => (
                ((head * (self.head_dim / x) + dim / x) * self.block_size + slot) * x + dim % x,
                (head * self.head_dim + dim) * self.block_size + slot,
            ),
            PagedKvLayout::Hnd => {
                let offset = (head * self.block_size + slot) * self.head_dim + dim;
                (offset, offset)
            }
        }
    }
}

// (queries, cached context) per sequence; sequences are padded to the longest query count.
pub fn check(
    device: &Device,
    geometry: Geometry,
    sequences: &[(usize, usize)],
    seed: u64,
) -> Result<()> {
    let Geometry {
        dtype,
        heads,
        kv_heads,
        head_dim,
        block_size,
        ..
    } = geometry;
    let mut rng = Lcg(seed);
    let stride = sequences.iter().map(|&(queries, _)| queries).max().unwrap();
    let tokens = sequences.len() * stride;
    // tables are wider than any sequence needs and every sequence owns a shuffled range of blocks
    let max_blocks = sequences
        .iter()
        .map(|&(queries, context)| (queries + context).div_ceil(block_size))
        .max()
        .unwrap()
        + 3;
    let step = SHUFFLE_PRIMES
        .into_iter()
        .find(|prime| max_blocks % prime != 0)
        .unwrap();
    let table = |seq: usize, page: usize| seq * max_blocks + (page * step + 1) % max_blocks;
    let blocks = sequences.len() * max_blocks;
    let (key_dims, value_dims) = geometry.cache_dims(blocks);
    let cache_len: usize = value_dims.iter().product();
    let mut keys = vec![f32::NAN; cache_len];
    let mut values = vec![f32::NAN; cache_len];
    for (seq, &(queries, context)) in sequences.iter().enumerate() {
        // everything outside the attended span stays NaN so a stray read poisons the output
        let first = geometry
            .window
            .map_or(0, |window| (context + 1).saturating_sub(window));
        for pos in first..context + queries {
            let block = table(seq, pos / block_size);
            for kv_head in 0..kv_heads {
                for dim in 0..head_dim {
                    let (key, value) = geometry.offsets(block, kv_head, pos % block_size, dim);
                    keys[key] = round(rng.next(), dtype);
                    values[value] = round(rng.next(), dtype);
                }
            }
        }
    }
    let query = rng.vec(tokens * heads * head_dim, dtype);
    let rel = rng.vec(tokens * heads * geometry.extent.max(1), DType::F32);
    let sinks = rng.vec(tokens * heads, DType::F32);
    let tables: Vec<u32> = (0..sequences.len())
        .flat_map(|seq| (0..max_blocks).map(move |page| (seq, page)))
        .map(|(seq, page)| table(seq, page) as u32)
        .collect();
    let plan = PagedPrefillPlan::new(
        &sequences
            .iter()
            .enumerate()
            .map(|(seq, &(queries, context))| PagedPrefillSequence {
                first_token: seq * stride,
                queries,
                context,
                table_row: seq,
            })
            .collect::<Vec<_>>(),
        heads / kv_heads,
        device,
    )?;
    let on_device = |data: &[f32], dims: &[usize], dtype: DType| {
        Tensor::from_slice(data, dims, device)?.to_dtype(dtype)
    };
    let rel_tensor = on_device(&rel, &[tokens, heads, geometry.extent.max(1)], DType::F32)?;
    let sinks_tensor = on_device(&sinks, &[tokens, heads], DType::F32)?;
    let attention = PagedPrefillAttention {
        query: &on_device(&query, &[tokens, heads, head_dim], dtype)?,
        key_cache: &on_device(&keys, &key_dims, dtype)?,
        value_cache: &on_device(&values, &value_dims, dtype)?,
        layout: geometry.layout,
        block_tables: &Tensor::from_vec(tables, (sequences.len(), max_blocks), device)?,
        plan: &plan,
        rel: (geometry.extent > 0).then_some(&rel_tensor),
        sinks: geometry.sinks.then_some(&sinks_tensor),
        scale: SCALE,
        window: geometry.window,
    };
    assert!(attention.supported());
    let got = attention
        .forward()?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;

    let group = heads / kv_heads;
    let rows: Vec<(usize, usize, usize, usize)> = sequences
        .iter()
        .enumerate()
        .flat_map(|(seq, &(queries, context))| {
            (0..queries).flat_map(move |query| {
                (0..heads).map(move |head| (seq, seq * stride + query, context + query, head))
            })
        })
        .collect();
    let stats: Vec<(f32, f64, f64, f64)> = rows
        .par_iter()
        .map(|&(seq, token, pos, head)| {
            let row = token * heads + head;
            let q = &query[row * head_dim..][..head_dim];
            let first = geometry.window.map_or(0, |w| (pos + 1).saturating_sub(w));
            let cell = |key: usize, dim: usize| {
                let block = table(seq, key / block_size);
                geometry.offsets(block, head / group, key % block_size, dim)
            };
            let logits: Vec<f32> = (first..=pos)
                .map(|key| {
                    let dot: f32 = (0..head_dim).map(|d| q[d] * keys[cell(key, d).0]).sum();
                    let bias = if pos - key < geometry.extent {
                        rel[row * geometry.extent + pos - key]
                    } else {
                        0.0
                    };
                    dot * SCALE + bias
                })
                .collect();
            let sink = geometry.sinks.then_some(sinks[row]);
            let maximum = logits
                .iter()
                .copied()
                .fold(sink.unwrap_or(f32::NEG_INFINITY), f32::max);
            let total: f32 = logits.iter().map(|v| (v - maximum).exp()).sum::<f32>()
                + sink.map_or(0.0, |sink| (sink - maximum).exp());
            let (mut worst, mut dot, mut got_sq, mut want_sq) = (0f32, 0f64, 0f64, 0f64);
            for dim in 0..head_dim {
                let want: f32 = logits
                    .iter()
                    .enumerate()
                    .map(|(i, v)| (v - maximum).exp() / total * values[cell(first + i, dim).1])
                    .sum();
                let got = got[row * head_dim + dim];
                assert!(got.is_finite(), "seq {seq} pos {pos} head {head} is {got}");
                worst = worst.max((got - want).abs());
                dot += f64::from(got) * f64::from(want);
                got_sq += f64::from(got) * f64::from(got);
                want_sq += f64::from(want) * f64::from(want);
            }
            (worst, dot, got_sq, want_sq)
        })
        .collect();
    let worst = stats.iter().map(|s| s.0).fold(0f32, f32::max);
    let (dot, got_sq, want_sq) = stats.iter().fold((0f64, 0f64, 0f64), |acc, s| {
        (acc.0 + s.1, acc.1 + s.2, acc.2 + s.3)
    });
    let cosine = dot / (got_sq.sqrt() * want_sq.sqrt());
    let tolerance = match dtype {
        DType::F16 => F16_MAX_ABS_ERROR,
        DType::F32 => F32_MAX_ABS_ERROR,
        _ => BF16_MAX_ABS_ERROR,
    };
    assert!(
        worst <= tolerance && cosine >= MIN_COSINE,
        "max abs error {worst}, cosine {cosine} for {sequences:?}"
    );
    Ok(())
}
