use std::fmt;
use std::sync::{atomic::AtomicUsize, Arc};

use candle_core::{DType, Device, Result, Tensor};
use candle_nn::Linear;

use crate::{
    IsqType, QuantMethod, QuantMethodConfig, QuantizeOntoGuard, QuantizedSerde, UnquantLinear,
};

#[cfg(feature = "cuda")]
mod ffi;
#[cfg(feature = "cuda")]
mod ops;

pub const AMAFLOAT_ROWS: usize = 4;
pub const AMAFLOAT_LB: u32 = 8;
#[cfg(feature = "cuda")]
const AMAFLOAT_GPS: usize = 16;

struct CpuWeights(amafloat_core::hgemv::HgemvLayout);

impl fmt::Debug for CpuWeights {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CpuWeights")
            .field("n", &self.0.n)
            .field("k", &self.0.k)
            .field("slices", &self.0.slices)
            .field("bytes", &self.0.bytes())
            .finish()
    }
}

#[derive(Debug)]
enum Storage {
    #[cfg(feature = "cuda")]
    Cuda(ops::CudaWeights),
    Cpu(CpuWeights),
}

#[derive(Debug)]
pub struct AmaFloatLayer {
    storage: Storage,
    bias: Option<Tensor>,
    n: usize,
    k: usize,
    device: Device,
}

impl AmaFloatLayer {
    pub fn can_quantize(w: &Tensor, device: &Device) -> Result<bool> {
        if w.dtype() != DType::BF16 || w.rank() != 2 {
            return Ok(false);
        }
        let (n, k) = w.dims2()?;
        if n == 0 || k == 0 || !k.is_multiple_of(256) || !n.is_multiple_of(AMAFLOAT_ROWS) {
            return Ok(false);
        }
        match device {
            Device::Cpu => Ok(true),
            #[cfg(feature = "cuda")]
            Device::Cuda(cuda_dev) => Ok(ops::prepare_hgemv(cuda_dev, k)?.is_some()),
            _ => Ok(false),
        }
    }

    pub fn quantize(w: &Tensor, bias: Option<&Tensor>, device: &Device) -> Result<Self> {
        if w.dtype() != DType::BF16 || w.rank() != 2 {
            candle_core::bail!(
                "AmaFloat requires a 2D BF16 weight tensor, got {:?} {:?}",
                w.dtype(),
                w.dims()
            );
        }
        let (n, k) = w.dims2()?;
        if n == 0 || k == 0 || !k.is_multiple_of(256) || !n.is_multiple_of(AMAFLOAT_ROWS) {
            candle_core::bail!(
                "AmaFloat requires K % 256 == 0 and N % {AMAFLOAT_ROWS} == 0, got [{n}, {k}]"
            );
        }

        let encode_layout = |slices: usize| -> Result<amafloat_core::hgemv::HgemvLayout> {
            let w_cpu = w.to_device(&Device::Cpu)?.contiguous()?;
            let w_bf16 = w_cpu.flatten_all()?.to_vec1::<half::bf16>()?;
            const _: () = assert!(
                std::mem::size_of::<half::bf16>() == 2 && std::mem::align_of::<half::bf16>() == 2
            );
            let w_u16: &[u16] =
                unsafe { std::slice::from_raw_parts(w_bf16.as_ptr().cast::<u16>(), w_bf16.len()) };
            amafloat_core::hgemv::encode(w_u16, n, k, AMAFLOAT_ROWS, slices, AMAFLOAT_LB)
                .map_err(candle_core::Error::msg)
        };

        let storage = match device {
            Device::Cpu => {
                let slices = amafloat_core::cpu::default_slices(
                    n,
                    AMAFLOAT_ROWS,
                    rayon::current_num_threads(),
                );
                Storage::Cpu(CpuWeights(encode_layout(slices)?))
            }
            #[cfg(feature = "cuda")]
            Device::Cuda(cuda_dev) => {
                let grid = ops::prepare_hgemv(cuda_dev, k)?.ok_or_else(|| {
                    candle_core::Error::Msg(format!(
                        "AmaFloat: K={k} exceeds device shared memory limit"
                    ))
                })?;

                let nw = (grid as usize) * 8;
                let g = n / AMAFLOAT_ROWS;
                let slices = (nw
                    * ((g as f64 / (nw * AMAFLOAT_GPS) as f64).round().max(1.0) as usize))
                    .min(g)
                    .max(1);

                Storage::Cuda(ops::CudaWeights::upload(
                    cuda_dev,
                    &encode_layout(slices)?,
                    grid,
                )?)
            }
            _ => candle_core::bail!("AmaFloat supports CUDA and CPU devices, got {device:?}"),
        };

        let bias = match bias {
            Some(b) => Some(b.to_device(device)?.to_dtype(DType::BF16)?.contiguous()?),
            None => None,
        };

        Ok(Self {
            storage,
            bias,
            n,
            k,
            device: device.clone(),
        })
    }

    pub fn compressed_bytes(&self) -> usize {
        match &self.storage {
            #[cfg(feature = "cuda")]
            Storage::Cuda(cw) => cw.bytes(),
            Storage::Cpu(cw) => cw.0.bytes(),
        }
    }

    pub(crate) fn apply_isq_from_dense(
        w: &Tensor,
        bias: Option<&Tensor>,
        device: &Device,
        n_quantized: &AtomicUsize,
        imatrix_weight: Option<Vec<f32>>,
        guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        if imatrix_weight.is_some() {
            candle_core::bail!("AmaFloat does not support imatrix.");
        }
        if !Self::can_quantize(w, device)? {
            let shape = w.dims().to_vec();
            crate::utils::isq::warn_skip_quantization(
                Some(&guard),
                guard.module_key(),
                Some("AmaFloat"),
                &shape,
                "requires a CUDA or CPU device, BF16 2D weight with K % 256 == 0, N % 4 == 0 (CUDA: K * 2 + 512 <= max shared memory)",
            );
            let _acquired_quantize_guard = guard.acquire(device);
            let w = w.to_device(device)?;
            let b = bias.map(|b| b.to_device(device)).transpose()?;
            return Ok(Arc::new(UnquantLinear::new(
                QuantMethodConfig::Unquantized(Linear::new(w, b)),
            )?));
        }

        let _acquired_quantize_guard = guard.acquire(device);
        n_quantized.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(Arc::new(Self::quantize(w, bias, device)?))
    }
}

impl QuantMethod for AmaFloatLayer {
    fn new(_method: QuantMethodConfig) -> Result<Self>
    where
        Self: Sized,
    {
        candle_core::bail!("AmaFloatLayer must be constructed via AmaFloatLayer::quantize")
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        match &self.storage {
            #[cfg(feature = "cuda")]
            Storage::Cuda(cw) => {
                let Device::Cuda(cuda_dev) = &self.device else {
                    candle_core::bail!("AmaFloatLayer device is not CUDA");
                };
                ops::dequant_bf16(cuda_dev, cw)
            }
            Storage::Cpu(cw) => {
                let bits = amafloat_core::cpu::dequant(&cw.0);
                let bf16s: Vec<half::bf16> = bits.into_iter().map(half::bf16::from_bits).collect();
                Tensor::from_vec(bf16s, (self.n, self.k), &Device::Cpu)
            }
        }
    }

    fn embedding_forward(&self, ids: &Tensor, out: crate::EmbeddingOutput) -> Result<Tensor> {
        let mut out_shape = ids.dims().to_vec();
        out_shape.push(self.k);
        if ids.elem_count() == 0 {
            return Tensor::zeros(out_shape, out.dtype, &self.device);
        }

        match &self.storage {
            #[cfg(feature = "cuda")]
            Storage::Cuda(cw) => {
                let Device::Cuda(cuda_dev) = &self.device else {
                    candle_core::bail!("AmaFloatLayer device is not CUDA");
                };
                let ids_dev = ids.to_device(&self.device)?;
                let gathered = ops::gather_rows(cuda_dev, cw, &ids_dev, out.scale)?;
                let gathered = gathered.reshape(out_shape)?;
                if out.dtype != DType::BF16 {
                    gathered.to_dtype(out.dtype)
                } else {
                    Ok(gathered)
                }
            }
            Storage::Cpu(cw) => {
                let ids_u32 = ids
                    .to_device(&Device::Cpu)?
                    .to_dtype(DType::U32)?
                    .flatten_all()?
                    .to_vec1::<u32>()?;
                let mut decoded = vec![0u16; ids_u32.len() * self.k];
                amafloat_core::cpu::decode_rows(&cw.0, &ids_u32, &mut decoded)
                    .map_err(candle_core::Error::msg)?;
                let bf16s: Vec<half::bf16> =
                    decoded.into_iter().map(half::bf16::from_bits).collect();
                let rows = Tensor::from_vec(bf16s, out_shape, &Device::Cpu)?;
                crate::embedding::finish_rows(rows, out)
            }
        }
    }

    fn forward_raw(&self, a: &Tensor) -> Result<Tensor> {
        let orig_dtype = a.dtype();
        let orig_dims = a.dims();
        if orig_dims.is_empty() {
            candle_core::bail!("AmaFloat forward expected input rank >= 1, got scalar");
        }
        let in_dim = *orig_dims.last().unwrap();
        if in_dim != self.k {
            candle_core::bail!(
                "AmaFloat forward input dim mismatch: expected {}, got {}",
                self.k,
                in_dim
            );
        }
        let m: usize = orig_dims[..orig_dims.len() - 1].iter().product();
        let mut out_shape = orig_dims.to_vec();
        *out_shape.last_mut().unwrap() = self.n;

        if m == 0 {
            return Tensor::zeros(out_shape, orig_dtype, a.device());
        }

        let a_bf16 = if orig_dtype != DType::BF16 {
            a.to_dtype(DType::BF16)?
        } else {
            a.clone()
        };

        let out = if m == 1 {
            match &self.storage {
                #[cfg(feature = "cuda")]
                Storage::Cuda(cw) => {
                    let Device::Cuda(cuda_dev) = &self.device else {
                        candle_core::bail!("AmaFloatLayer device is not CUDA");
                    };
                    let y = ops::hgemv(cuda_dev, cw, &a_bf16, self.bias.as_ref())?;
                    y.reshape(out_shape)?
                }
                Storage::Cpu(cw) => {
                    let x_bf16 = a_bf16.flatten_all()?.to_vec1::<half::bf16>()?;
                    let x_f32: Vec<f32> = x_bf16.into_iter().map(half::bf16::to_f32).collect();
                    let mut y_f32 = vec![0.0f32; self.n];
                    amafloat_core::cpu::gemv(&cw.0, &x_f32, &mut y_f32);
                    let y_bf16: Vec<half::bf16> = match &self.bias {
                        Some(b) => {
                            let b_bf16 = b.flatten_all()?.to_vec1::<half::bf16>()?;
                            y_f32
                                .into_iter()
                                .zip(b_bf16)
                                .map(|(v, bv)| {
                                    let o = half::bf16::from_f32(v);
                                    half::bf16::from_f32(o.to_f32() + bv.to_f32())
                                })
                                .collect()
                        }
                        None => y_f32.into_iter().map(half::bf16::from_f32).collect(),
                    };
                    Tensor::from_vec(y_bf16, (self.n,), &Device::Cpu)?.reshape(out_shape)?
                }
            }
        } else {
            let w_bf16 = self.dequantize_w()?;
            let a_2d = a_bf16.contiguous()?.reshape((m, self.k))?;
            let out_2d = a_2d.matmul(&w_bf16.t()?)?;
            drop(w_bf16);
            let out_2d = match &self.bias {
                Some(b) => out_2d.broadcast_add(b)?,
                None => out_2d,
            };
            out_2d.reshape(out_shape)?
        };

        if orig_dtype != DType::BF16 {
            out.to_dtype(orig_dtype)
        } else {
            Ok(out)
        }
    }

    fn quantized_act_type(&self) -> Option<DType> {
        None
    }

    fn dtype_and_device(&self) -> (DType, Device) {
        (DType::BF16, self.device.clone())
    }

    fn plan_isq(&self, request: &crate::IsqRequest) -> Result<crate::IsqPlanParams> {
        Ok(crate::plan_weight_isq(
            DType::BF16,
            self.device.clone(),
            vec![self.n, self.k],
            request,
            true,
        ))
    }

    fn has_bias(&self) -> bool {
        self.bias.is_some()
    }

    fn add_delta_w(&self, delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        let w = (&self.dequantize_w()? + delta)?;
        if Self::can_quantize(&w, &self.device)? {
            Ok(Arc::new(Self::quantize(
                &w,
                self.bias.as_ref(),
                &self.device,
            )?))
        } else {
            Ok(Arc::new(UnquantLinear::new(
                QuantMethodConfig::Unquantized(Linear::new(w, self.bias.clone())),
            )?))
        }
    }

    fn apply_isq(
        self: Arc<Self>,
        dtype: Option<IsqType>,
        device: Device,
        n_quantized: &AtomicUsize,
        imatrix_weight: Option<Vec<f32>>,
        guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        if dtype == Some(IsqType::AmaFloat) && self.device.same_device(&device) {
            if imatrix_weight.is_some() {
                candle_core::bail!("AmaFloat does not support imatrix.");
            }
            n_quantized.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(self);
        }
        Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
            Linear::new(self.dequantize_w()?, self.bias.clone()),
        ))?)
        .apply_isq(dtype, device, n_quantized, imatrix_weight, guard)
    }
}

impl QuantizedSerde for AmaFloatLayer {
    fn name(&self) -> &'static str {
        "amafloat"
    }

    fn isq_serde_supported(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod test_util {
    use super::*;

    pub fn make_bf16_weights(n: usize, k: usize, seed: u64, device: &Device) -> Result<Tensor> {
        let mut x = seed | 1;
        let vals: Vec<half::bf16> = (0..n * k)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let u = (x >> 11) as f64 / (1u64 << 53) as f64;
                let g = (u - 0.5) * 0.08 * (1.0 + 25.0 * (u - 0.5).powi(4));
                half::bf16::from_f32(g as f32)
            })
            .collect();
        Tensor::from_vec(vals, (n, k), device)
    }
}

#[cfg(all(test, feature = "cuda"))]
mod cuda_tests {
    use super::test_util::make_bf16_weights;
    use super::*;
    use crate::EmbeddingOutput;

    #[test]
    fn amafloat_hgemv_m1_and_dequant_match_bf16() -> Result<()> {
        let device = Device::new_cuda(0)?;
        // K > 6144 stages x as bf16 in shared memory; 28672 did not fit as f32.
        for &(n, k) in &[(256usize, 512usize), (1024, 1024), (256, 8192), (64, 28672)] {
            let w = make_bf16_weights(n, k, (n * 17 + k) as u64, &device)?;
            let bias = make_bf16_weights(1, n, 999, &device)?.squeeze(0)?;

            // Lossless dequantize_w check (bit-for-bit identical)
            let layer_nobias = AmaFloatLayer::quantize(&w, None, &device)?;
            let deq = layer_nobias.dequantize_w()?;
            let w_bits: Vec<u16> = w
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<half::bf16>()?
                .into_iter()
                .map(half::bf16::to_bits)
                .collect();
            let deq_bits: Vec<u16> = deq
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<half::bf16>()?
                .into_iter()
                .map(half::bf16::to_bits)
                .collect();
            assert_eq!(w_bits, deq_bits, "dequantize_w mismatch for {n}x{k}");

            // M == 1 without bias and with bias, [1, K] and [1, 1, K]
            let x2 = make_bf16_weights(1, k, 12345, &device)?;
            let x3 = x2.unsqueeze(0)?;

            let ref_nobias =
                UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(w.clone(), None)))?;
            let out_nobias = layer_nobias.forward(&x2)?;
            let exp_nobias = ref_nobias.forward(&x2)?;
            let diff_nobias = (out_nobias.to_dtype(DType::F32)?
                - exp_nobias.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
            assert!(diff_nobias <= 0.05, "m=1 nobias diff={diff_nobias}");

            let layer_bias = AmaFloatLayer::quantize(&w, Some(&bias), &device)?;
            let ref_bias =
                UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(w, Some(bias))))?;
            let out_bias = layer_bias.forward(&x3)?;
            assert_eq!(out_bias.dims(), &[1, 1, n]);
            let exp_bias = ref_bias.forward(&x3)?;
            let diff_bias = (out_bias.to_dtype(DType::F32)? - exp_bias.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(diff_bias <= 0.05, "m=1 bias diff={diff_bias}");
        }
        Ok(())
    }

    #[test]
    fn amafloat_prefill_m_gt_1_matches_bf16() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let (n, k, m) = (512usize, 512usize, 7usize);
        let w = make_bf16_weights(n, k, 4242, &device)?;
        let bias = make_bf16_weights(1, n, 777, &device)?.squeeze(0)?;
        let x = make_bf16_weights(m, k, 888, &device)?.unsqueeze(0)?;

        let layer = AmaFloatLayer::quantize(&w, Some(&bias), &device)?;
        let ref_layer = UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(
            w.clone(),
            Some(bias.clone()),
        )))?;

        let out = layer.forward(&x)?;
        let exp_ref = ref_layer.forward(&x)?;
        let exp_cublas = x
            .reshape((m, k))?
            .matmul(&w.t()?)?
            .broadcast_add(&bias)?
            .unsqueeze(0)?;
        assert_eq!(out.dims(), &[1, m, n]);

        let out_bits: Vec<u16> = out
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<half::bf16>()?
            .into_iter()
            .map(half::bf16::to_bits)
            .collect();
        let cublas_bits: Vec<u16> = exp_cublas
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<half::bf16>()?
            .into_iter()
            .map(half::bf16::to_bits)
            .collect();
        assert_eq!(
            out_bits, cublas_bits,
            "prefill M>1 must match cuBLAS BF16 matmul bit-for-bit"
        );
        let diff_ref = (out.to_dtype(DType::F32)? - exp_ref.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(diff_ref <= 0.05, "m={m} diff vs UnquantLinear={diff_ref}");
        Ok(())
    }

    #[test]
    fn amafloat_embedding_forward_matches_dense() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let (n, k) = (260usize, 512usize);
        let w = make_bf16_weights(n, k, 31415, &device)?;
        let layer = AmaFloatLayer::quantize(&w, None, &device)?;
        let ref_layer = UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(w, None)))?;

        let ids = Tensor::from_vec(vec![0u32, 1, 3, 4, 17, 129, 256, 259], (2, 4), &device)?;
        for out_cfg in [
            EmbeddingOutput::from(DType::BF16),
            EmbeddingOutput::scaled(DType::BF16, 32.0),
        ] {
            let out = layer.embedding_forward(&ids, out_cfg)?;
            let exp = ref_layer.embedding_forward(&ids, out_cfg)?;
            assert_eq!(out.dims(), &[2, 4, k]);
            let out_bits: Vec<u16> = out
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<half::bf16>()?
                .into_iter()
                .map(half::bf16::to_bits)
                .collect();
            let exp_bits: Vec<u16> = exp
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<half::bf16>()?
                .into_iter()
                .map(half::bf16::to_bits)
                .collect();
            assert_eq!(out_bits, exp_bits, "embedding_forward mismatch");
        }
        Ok(())
    }

    #[test]
    fn amafloat_hgemv_large_k_smem_boundary_and_monotonic_optin() -> Result<()> {
        let device = Device::new_cuda(0)?;

        let check_m1 = |layer: &AmaFloatLayer, w: &Tensor, k: usize, label: &str| -> Result<()> {
            let x = make_bf16_weights(1, k, 54321, &device)?;
            let ref_layer =
                UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(w.clone(), None)))?;
            let out = layer.forward(&x)?;
            let exp = ref_layer.forward(&x)?;
            let diff = (out.to_dtype(DType::F32)? - exp.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(diff <= 0.05, "{label} m=1 diff={diff}");
            Ok(())
        };

        // Exact 48 KiB dynamic shared memory + 512 B static LUT boundary.
        let k_boundary = 24576usize;
        let w_boundary = make_bf16_weights(64, k_boundary, 1001, &device)?;
        let layer_boundary = AmaFloatLayer::quantize(&w_boundary, None, &device)?;
        check_m1(&layer_boundary, &w_boundary, k_boundary, "K=24576")?;

        // Prepare larger K first, then smaller K > 24320, ensuring maxDynamicSharedMemorySize
        // is not lowered for the larger layer.
        let k_big = 28672usize;
        let k_mid = 25600usize;
        let w_big = make_bf16_weights(64, k_big, 2002, &device)?;
        let layer_big = AmaFloatLayer::quantize(&w_big, None, &device)?;
        let w_mid = make_bf16_weights(64, k_mid, 3003, &device)?;
        let layer_mid = AmaFloatLayer::quantize(&w_mid, None, &device)?;
        check_m1(&layer_big, &w_big, k_big, "K=28672 after K=25600")?;
        check_m1(&layer_mid, &w_mid, k_mid, "K=25600")?;

        // Oversized K must be rejected cleanly without leaving a sticky CUDA error.
        let huge = Tensor::zeros((4, 262_144), DType::BF16, &Device::Cpu)?;
        assert!(!AmaFloatLayer::can_quantize(&huge, &device)?);
        check_m1(&layer_mid, &w_mid, k_mid, "K=25600 after oversized reject")?;
        Ok(())
    }

    #[test]
    fn amafloat_fallback_on_incompatible_shape_or_dtype() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let n_quantized = AtomicUsize::new(0);

        for (shape, dtype) in [
            ((64, 128), DType::BF16), // K % 256 != 0
            ((6, 256), DType::BF16),  // N % 4 != 0
            ((64, 256), DType::F32),  // not BF16
        ] {
            let w = Tensor::zeros(shape, dtype, &Device::Cpu)?;
            let layer = Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
                Linear::new(w, None),
            ))?);
            let res = layer.apply_isq(
                Some(IsqType::AmaFloat),
                device.clone(),
                &n_quantized,
                None,
                QuantizeOntoGuard::new(),
            )?;
            assert_eq!(res.name(), "unquant-linear");
            assert_eq!(n_quantized.load(std::sync::atomic::Ordering::Relaxed), 0);
        }
        Ok(())
    }
}

#[cfg(test)]
mod cpu_tests {
    use super::test_util::make_bf16_weights;
    use super::*;
    use crate::EmbeddingOutput;

    #[test]
    fn amafloat_cpu_hgemv_m1_and_dequant_match_bf16() -> Result<()> {
        let device = Device::Cpu;
        // K > 6144 stages x as bf16 in shared memory; 28672 did not fit as f32.
        for &(n, k) in &[(256usize, 512usize), (1024, 1024), (256, 8192), (64, 28672)] {
            let w = make_bf16_weights(n, k, (n * 17 + k) as u64, &device)?;
            let bias = make_bf16_weights(1, n, 999, &device)?.squeeze(0)?;

            let layer_nobias = AmaFloatLayer::quantize(&w, None, &device)?;
            let deq = layer_nobias.dequantize_w()?;
            let w_bits: Vec<u16> = w
                .flatten_all()?
                .to_vec1::<half::bf16>()?
                .into_iter()
                .map(half::bf16::to_bits)
                .collect();
            let deq_bits: Vec<u16> = deq
                .flatten_all()?
                .to_vec1::<half::bf16>()?
                .into_iter()
                .map(half::bf16::to_bits)
                .collect();
            assert_eq!(w_bits, deq_bits, "dequantize_w mismatch for {n}x{k}");

            let x2 = make_bf16_weights(1, k, 12345, &device)?;
            let x3 = x2.unsqueeze(0)?;

            let ref_nobias =
                UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(w.clone(), None)))?;
            let out_nobias = layer_nobias.forward(&x2)?;
            let exp_nobias = ref_nobias.forward(&x2)?;
            let diff_nobias = (out_nobias.to_dtype(DType::F32)?
                - exp_nobias.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
            assert!(diff_nobias <= 0.05, "m=1 nobias diff={diff_nobias}");

            let layer_bias = AmaFloatLayer::quantize(&w, Some(&bias), &device)?;
            let ref_bias =
                UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(w, Some(bias))))?;
            let out_bias = layer_bias.forward(&x3)?;
            assert_eq!(out_bias.dims(), &[1, 1, n]);
            let exp_bias = ref_bias.forward(&x3)?;
            let diff_bias = (out_bias.to_dtype(DType::F32)? - exp_bias.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(diff_bias <= 0.05, "m=1 bias diff={diff_bias}");

            let x_f32 = x2.to_dtype(DType::F32)?;
            let out_f32 = layer_bias.forward(&x_f32)?;
            assert_eq!(out_f32.dtype(), DType::F32);
        }
        Ok(())
    }

    #[test]
    fn amafloat_cpu_prefill_m_gt_1_matches_bf16() -> Result<()> {
        let device = Device::Cpu;
        let (n, k, m) = (512usize, 512usize, 7usize);
        let w = make_bf16_weights(n, k, 4242, &device)?;
        let bias = make_bf16_weights(1, n, 777, &device)?.squeeze(0)?;
        let x = make_bf16_weights(m, k, 888, &device)?.unsqueeze(0)?;

        let layer = AmaFloatLayer::quantize(&w, Some(&bias), &device)?;
        let ref_layer = UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(
            w.clone(),
            Some(bias.clone()),
        )))?;

        let out = layer.forward(&x)?;
        let exp_ref = ref_layer.forward(&x)?;
        let exp_matmul = x
            .reshape((m, k))?
            .matmul(&w.t()?)?
            .broadcast_add(&bias)?
            .unsqueeze(0)?;
        assert_eq!(out.dims(), &[1, m, n]);

        let out_bits: Vec<u16> = out
            .flatten_all()?
            .to_vec1::<half::bf16>()?
            .into_iter()
            .map(half::bf16::to_bits)
            .collect();
        let matmul_bits: Vec<u16> = exp_matmul
            .flatten_all()?
            .to_vec1::<half::bf16>()?
            .into_iter()
            .map(half::bf16::to_bits)
            .collect();
        assert_eq!(
            out_bits, matmul_bits,
            "prefill M>1 must match CPU BF16 matmul bit-for-bit"
        );
        let diff_ref = (out.to_dtype(DType::F32)? - exp_ref.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(diff_ref <= 0.05, "m={m} diff vs UnquantLinear={diff_ref}");
        Ok(())
    }

    #[test]
    fn amafloat_cpu_embedding_forward_matches_dense() -> Result<()> {
        let device = Device::Cpu;
        let (n, k) = (260usize, 512usize);
        let w = make_bf16_weights(n, k, 31415, &device)?;
        let layer = AmaFloatLayer::quantize(&w, None, &device)?;
        let ref_layer = UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(w, None)))?;

        let ids = Tensor::from_vec(vec![0u32, 1, 3, 4, 17, 129, 256, 259], (2, 4), &device)?;
        for out_cfg in [
            EmbeddingOutput::from(DType::BF16),
            EmbeddingOutput::scaled(DType::BF16, 32.0),
        ] {
            let out = layer.embedding_forward(&ids, out_cfg)?;
            let exp = ref_layer.embedding_forward(&ids, out_cfg)?;
            assert_eq!(out.dims(), &[2, 4, k]);
            let out_bits: Vec<u16> = out
                .flatten_all()?
                .to_vec1::<half::bf16>()?
                .into_iter()
                .map(half::bf16::to_bits)
                .collect();
            let exp_bits: Vec<u16> = exp
                .flatten_all()?
                .to_vec1::<half::bf16>()?
                .into_iter()
                .map(half::bf16::to_bits)
                .collect();
            assert_eq!(out_bits, exp_bits, "embedding_forward mismatch");
        }
        Ok(())
    }

    #[test]
    fn amafloat_cpu_add_delta_w_and_apply_isq() -> Result<()> {
        let device = Device::Cpu;
        let (n, k) = (64usize, 256usize);
        let w = make_bf16_weights(n, k, 2026, &device)?;
        let delta = make_bf16_weights(n, k, 4096, &device)?;
        let expected_w = (&w + &delta)?;
        let expected_bits: Vec<u16> = expected_w
            .flatten_all()?
            .to_vec1::<half::bf16>()?
            .into_iter()
            .map(half::bf16::to_bits)
            .collect();
        let w_bits: Vec<u16> = w
            .flatten_all()?
            .to_vec1::<half::bf16>()?
            .into_iter()
            .map(half::bf16::to_bits)
            .collect();

        let layer = Arc::new(AmaFloatLayer::quantize(&w, None, &device)?);
        let updated = layer.add_delta_w(&delta)?;
        assert_eq!(updated.name(), "amafloat");
        let updated_bits: Vec<u16> = updated
            .dequantize_w()?
            .flatten_all()?
            .to_vec1::<half::bf16>()?
            .into_iter()
            .map(half::bf16::to_bits)
            .collect();
        assert_eq!(updated_bits, expected_bits);

        let n_quantized = AtomicUsize::new(0);
        let kept = layer.clone().apply_isq(
            Some(IsqType::AmaFloat),
            device.clone(),
            &n_quantized,
            None,
            QuantizeOntoGuard::new(),
        )?;
        assert_eq!(kept.name(), "amafloat");
        assert_eq!(n_quantized.load(std::sync::atomic::Ordering::Relaxed), 1);

        let imatrix_err = layer
            .clone()
            .apply_isq(
                Some(IsqType::AmaFloat),
                device.clone(),
                &n_quantized,
                Some(vec![1.0; k]),
                QuantizeOntoGuard::new(),
            )
            .unwrap_err()
            .to_string();
        assert!(imatrix_err.contains("imatrix"), "{imatrix_err}");

        let unquant = layer.clone().apply_isq(
            None,
            device.clone(),
            &n_quantized,
            None,
            QuantizeOntoGuard::new(),
        )?;
        assert_eq!(unquant.name(), "unquant-linear");
        let unquant_bits: Vec<u16> = unquant
            .dequantize_w()?
            .flatten_all()?
            .to_vec1::<half::bf16>()?
            .into_iter()
            .map(half::bf16::to_bits)
            .collect();
        assert_eq!(unquant_bits, w_bits);

        let requant = layer.apply_isq(
            Some(IsqType::Q8_0),
            device,
            &n_quantized,
            None,
            QuantizeOntoGuard::new(),
        )?;
        assert_eq!(requant.name(), "gguf");
        Ok(())
    }

    #[test]
    fn amafloat_cpu_fallback_on_incompatible_shape_or_dtype() -> Result<()> {
        let device = Device::Cpu;
        let n_quantized = AtomicUsize::new(0);

        for (shape, dtype) in [
            ((64, 128), DType::BF16), // K % 256 != 0
            ((6, 256), DType::BF16),  // N % 4 != 0
            ((64, 256), DType::F32),  // not BF16
        ] {
            let w = Tensor::zeros(shape, dtype, &Device::Cpu)?;
            let layer = Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
                Linear::new(w, None),
            ))?);
            let res = layer.apply_isq(
                Some(IsqType::AmaFloat),
                device.clone(),
                &n_quantized,
                None,
                QuantizeOntoGuard::new(),
            )?;
            assert_eq!(res.name(), "unquant-linear");
            assert_eq!(n_quantized.load(std::sync::atomic::Ordering::Relaxed), 0);
        }
        Ok(())
    }
}
