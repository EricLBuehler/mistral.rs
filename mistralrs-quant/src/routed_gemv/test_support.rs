use candle_core::{DType, Device, Result, Tensor};
use float8::F8E4M3;
use half::bf16;

use super::{RoutedCodec, RoutedWeights};

pub(super) const FP4_VALUES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
pub(super) const FP4_SIGN: u8 = 8;
pub(super) const E8M0_BIAS: i32 = 127;
pub(super) const E8M0_SPAN: u64 = 7;
pub(super) const E8M0_LOW: i32 = 122;
pub(super) const MX_GROUP: usize = 32;
pub(super) const BF16_TOL: f32 = 1e-2;
pub(super) const F32_TOL: f32 = 1e-4;
pub(super) const SHARED_WEIGHT_SHAPE: [usize; 3] = [9, 17, 64];
pub(super) const SHARED_ROUTES: [[usize; 2]; 8] = [
    [2, 8],
    [3, 3],
    [4, 8],
    [5, 1],
    [7, 8],
    [8, 5],
    [16, 8],
    [16, 16],
];

pub(super) struct Rng(pub(super) u64);

impl Rng {
    pub(super) fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }

    pub(super) fn uniform(&mut self) -> f32 {
        (self.next() % 2_000_001) as f32 / 1_000_000.0 - 1.0
    }

    pub(super) fn bytes(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| self.next() as u8).collect()
    }

    pub(super) fn e4m3(&mut self, magnitude: f32) -> u8 {
        F8E4M3::from_f32(self.uniform() * magnitude).to_bits()
    }

    pub(super) fn e8m0(&mut self) -> u8 {
        (E8M0_LOW + (self.next() % E8M0_SPAN) as i32) as u8
    }
}

pub(super) fn fp4(nibble: u8) -> f32 {
    let value = FP4_VALUES[(nibble & 7) as usize];
    if nibble & FP4_SIGN != 0 {
        -value
    } else {
        value
    }
}

pub(super) fn e8m0(value: u8) -> f32 {
    2f32.powi(value as i32 - E8M0_BIAS)
}

/// Device-side routed weights plus the host dequantization `[E, N, K]` they encode.
pub(super) struct Case {
    pub(super) weights: RoutedWeights,
    pub(super) dense: Vec<f32>,
}

pub(super) fn u8_tensor(data: Vec<u8>, shape: &[usize], dev: &Device) -> Result<Tensor> {
    Tensor::from_vec(data, shape, dev)
}

pub(super) fn mx(rng: &mut Rng, [e, n, k]: [usize; 3], fp8: bool, dev: &Device) -> Result<Case> {
    let scales = (0..e * n * k / MX_GROUP)
        .map(|_| rng.e8m0())
        .collect::<Vec<_>>();
    let (data, dense, data_shape) = if fp8 {
        let data = (0..e * n * k).map(|_| rng.e4m3(4.0)).collect::<Vec<_>>();
        let dense = data
            .iter()
            .enumerate()
            .map(|(i, &b)| F8E4M3::from_bits(b).to_f32() * e8m0(scales[i / MX_GROUP]))
            .collect();
        (data, dense, vec![e, n, k])
    } else {
        let data = rng.bytes(e * n * k / 2);
        let mut dense = Vec::with_capacity(e * n * k);
        for (i, byte) in data.iter().enumerate() {
            for (j, nibble) in [byte & 15, byte >> 4].into_iter().enumerate() {
                dense.push(fp4(nibble) * e8m0(scales[(2 * i + j) / MX_GROUP]));
            }
        }
        (data, dense, vec![e, n, k / 2])
    };
    Ok(Case {
        weights: RoutedWeights::new(
            if fp8 {
                RoutedCodec::Mxfp8
            } else {
                RoutedCodec::Mxfp4
            },
            u8_tensor(data, &data_shape, dev)?,
            u8_tensor(scales, &[e, n, k / MX_GROUP], dev)?,
            None,
            None,
            [e, n, k],
        ),
        dense,
    })
}

pub(super) fn afq(
    rng: &mut Rng,
    [e, n, k]: [usize; 3],
    bits: usize,
    group: usize,
    dtype: DType,
    dev: &Device,
) -> Result<Case> {
    let codes = (0..e * n * k)
        .map(|_| (rng.next() % (1 << bits)) as u32)
        .collect::<Vec<_>>();
    let mut packed = vec![0u8; e * n * k * bits / 8];
    for (i, &code) in codes.iter().enumerate() {
        for bit in 0..bits {
            if code >> bit & 1 == 1 {
                let at = i * bits + bit;
                packed[at / 8] |= 1 << (at % 8);
            }
        }
    }
    let groups = e * n * k / group;
    let round = |v: f32| bf16::from_f32(v).to_f32();
    let scales = (0..groups)
        .map(|_| round(0.002 + rng.uniform().abs() * 0.01))
        .collect::<Vec<_>>();
    // centered like real affine quantization so GLU gates are not all saturated
    let mid = (1u32 << (bits - 1)) as f32;
    let biases = scales
        .iter()
        .map(|s| round(-mid * s + rng.uniform() * 0.002))
        .collect::<Vec<_>>();
    let dense = codes
        .iter()
        .enumerate()
        .map(|(i, &q)| q as f32 * scales[i / group] + biases[i / group])
        .collect();
    let affine = |v: Vec<f32>| Tensor::from_vec(v, (e, n, k / group), dev)?.to_dtype(dtype);
    Ok(Case {
        weights: RoutedWeights::new(
            RoutedCodec::Afq { bits, group },
            u8_tensor(packed, &[e, n, k * bits / 8], dev)?,
            affine(scales)?,
            Some(affine(biases)?),
            None,
            [e, n, k],
        ),
        dense,
    })
}

pub(super) fn random(rng: &mut Rng, shape: &[usize], dtype: DType, dev: &Device) -> Result<Tensor> {
    let len = shape.iter().product::<usize>();
    let values = (0..len).map(|_| rng.uniform()).collect::<Vec<_>>();
    Tensor::from_vec(values, shape, dev)?.to_dtype(dtype)
}

// rows [routes, K] f32 against each route's dense expert -> [routes, N]
pub(super) fn reference(
    case: &Case,
    rows: &[Vec<f32>],
    ids: &[u32],
    bias: Option<&[f32]>,
) -> Vec<Vec<f32>> {
    let (n, k) = (case.weights.n, case.weights.k);
    ids.iter()
        .zip(rows)
        .map(|(&e, x)| {
            (0..n)
                .map(|row| {
                    let w = &case.dense[(e as usize * n + row) * k..][..k];
                    let dot = w.iter().zip(x).map(|(a, b)| a * b).sum::<f32>();
                    dot + bias.map_or(0.0, |b| b[e as usize * n + row])
                })
                .collect()
        })
        .collect()
}

pub(super) fn host(t: &Tensor) -> Result<Vec<f32>> {
    t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()
}

pub(super) fn rows_of(x: &Tensor) -> Result<Vec<Vec<f32>>> {
    let k = x.dim(candle_core::D::Minus1)?;
    Ok(host(x)?.chunks(k).map(<[f32]>::to_vec).collect())
}

pub(super) fn check(name: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let err = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f32>()
        .sqrt();
    let norm = want.iter().map(|b| b * b).sum::<f32>().sqrt().max(1e-12);
    assert!(
        err / norm < tol,
        "{name}: rel err {} >= {tol}; got {:?} want {:?}",
        err / norm,
        &got[..got.len().min(6)],
        &want[..want.len().min(6)]
    );
    assert!(
        got.iter().all(|v| v.is_finite()),
        "{name}: non-finite output"
    );
}

pub(super) fn shared_ids(rng: &mut Rng, routes: usize, experts: usize) -> Vec<u32> {
    (0..routes)
        .map(|_| (rng.next() % experts as u64) as u32)
        .collect()
}
