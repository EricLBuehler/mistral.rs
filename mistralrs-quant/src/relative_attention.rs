use candle_core::{
    backend::BackendStorage, CpuStorage, CustomOp3, DType, Layout, Result, Shape, Tensor, WithDType,
};
use rayon::prelude::*;

#[cfg(feature = "cuda")]
use crate::utils::{slice_ptr_mut_on_stream, slice_ptr_on_stream};
#[cfg(feature = "cuda")]
use candle_core::cuda::CudaStorage;

#[cfg(feature = "cuda")]
const CUDA_DTYPE_F32: i32 = 0;
#[cfg(feature = "cuda")]
const CUDA_DTYPE_F16: i32 = 1;
#[cfg(feature = "cuda")]
const CUDA_DTYPE_BF16: i32 = 2;

#[cfg(feature = "cuda")]
extern "C" {
    fn launch_relative_sink_softmax(
        logits: *const std::ffi::c_void,
        rel: *const f32,
        sinks: *const f32,
        out: *mut std::ffi::c_void,
        rows: i64,
        queries: i32,
        keys: i32,
        extent: i32,
        window: i32,
        first_distance: i32,
        scale: f32,
        dtype: i32,
        stream: candle_core::cuda::cudarc::driver::sys::CUstream,
    ) -> i32;
}

/// Geometry of one attention block whose keys end at or after its queries.
#[derive(Clone, Copy, Debug)]
pub struct RelativeSinkSoftmax {
    /// Scale applied to the raw query-key products.
    pub scale: f32,
    /// Backward distance from the first query to the first key.
    pub first_distance: usize,
    /// Number of most recent positions a query may attend to, itself included.
    pub window: Option<usize>,
}

struct Op {
    cfg: RelativeSinkSoftmax,
    queries: usize,
    keys: usize,
    extent: usize,
}

impl Op {
    // Inclusive key range query `query` may attend to, and its distance to key 0.
    fn span(&self, query: usize) -> (usize, usize, usize) {
        let this = self.cfg.first_distance + query;
        let lo = self
            .cfg
            .window
            .map_or(0, |window| (this + 1).saturating_sub(window));
        (lo, this.min(self.keys - 1), this)
    }

    fn cpu<T: WithDType + Copy + Send + Sync>(
        &self,
        logits: &[T],
        rel: &[f32],
        sinks: &[f32],
    ) -> Vec<T> {
        let mut out = vec![T::from_f64(0.0); logits.len()];
        out.par_chunks_mut(self.keys)
            .enumerate()
            .for_each(|(row, out)| {
                let (lo, hi, this) = self.span(row % self.queries);
                let logits = &logits[row * self.keys..][..self.keys];
                let bias = &rel[row * self.extent..][..self.extent];
                let value = |key: usize| {
                    let raw = logits[key].to_f64() as f32 * self.cfg.scale;
                    raw + bias.get(this - key).copied().unwrap_or(0.0)
                };
                let sink = sinks[row];
                let maximum = (lo..=hi).map(value).fold(sink, f32::max);
                let total = (lo..=hi)
                    .map(|key| (value(key) - maximum).exp())
                    .sum::<f32>()
                    + (sink - maximum).exp();
                for (key, prob) in out.iter_mut().enumerate().take(hi + 1).skip(lo) {
                    *prob = T::from_f64(((value(key) - maximum).exp() / total) as f64);
                }
            });
        out
    }
}

fn contiguous_start(layout: &Layout, name: &str) -> Result<usize> {
    match layout.contiguous_offsets() {
        Some((start, _)) => Ok(start),
        None => candle_core::bail!("relative_sink_softmax: {name} must be contiguous"),
    }
}

impl CustomOp3 for Op {
    fn name(&self) -> &'static str {
        "relative-sink-softmax"
    }

    fn cpu_fwd(
        &self,
        logits: &CpuStorage,
        logits_l: &Layout,
        rel: &CpuStorage,
        rel_l: &Layout,
        sinks: &CpuStorage,
        sinks_l: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let rel = &rel.as_slice::<f32>()?[contiguous_start(rel_l, "rel")?..];
        let sinks = &sinks.as_slice::<f32>()?[contiguous_start(sinks_l, "sinks")?..];
        let start = contiguous_start(logits_l, "logits")?;
        let len = logits_l.shape().elem_count();
        macro_rules! run {
            ($ty:ty) => {
                <$ty>::to_cpu_storage_owned(self.cpu(
                    &logits.as_slice::<$ty>()?[start..start + len],
                    rel,
                    sinks,
                ))
            };
        }
        let out = match logits.dtype() {
            DType::F32 => run!(f32),
            DType::F16 => run!(half::f16),
            DType::BF16 => run!(half::bf16),
            dtype => candle_core::bail!("relative_sink_softmax: unsupported dtype {dtype:?}"),
        };
        Ok((out, logits_l.shape().clone()))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        logits: &CudaStorage,
        logits_l: &Layout,
        rel: &CudaStorage,
        rel_l: &Layout,
        sinks: &CudaStorage,
        sinks_l: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let device = logits.device();
        let stream = device.cuda_stream();
        let elems = logits_l.shape().elem_count();
        let rows = elems / self.keys;
        let (rel_ptr, _rel_guard) = slice_ptr_on_stream(
            rel.as_cuda_slice::<f32>()?,
            contiguous_start(rel_l, "rel")?,
            &stream,
        );
        let (sinks_ptr, _sinks_guard) = slice_ptr_on_stream(
            sinks.as_cuda_slice::<f32>()?,
            contiguous_start(sinks_l, "sinks")?,
            &stream,
        );
        let start = contiguous_start(logits_l, "logits")?;
        macro_rules! launch {
            ($ty:ty, $dtype:expr) => {{
                let input = logits.as_cuda_slice::<$ty>()?;
                // Every element is written by the kernel.
                let mut output = unsafe { device.alloc::<$ty>(elems)? };
                {
                    let (input_ptr, _input_guard) = slice_ptr_on_stream(input, start, &stream);
                    let (output_ptr, _output_guard) =
                        slice_ptr_mut_on_stream(&mut output, 0, &stream);
                    let status = unsafe {
                        launch_relative_sink_softmax(
                            input_ptr as *const std::ffi::c_void,
                            rel_ptr as *const f32,
                            sinks_ptr as *const f32,
                            output_ptr as *mut std::ffi::c_void,
                            rows as i64,
                            self.queries as i32,
                            self.keys as i32,
                            self.extent as i32,
                            self.cfg.window.unwrap_or(0) as i32,
                            self.cfg.first_distance as i32,
                            self.cfg.scale,
                            $dtype,
                            stream.cu_stream(),
                        )
                    };
                    if status != 0 {
                        candle_core::bail!(
                            "relative_sink_softmax launch failed with CUDA error {status}"
                        );
                    }
                }
                CudaStorage::wrap_cuda_slice(output, device.clone())
            }};
        }
        let out = match logits.dtype() {
            DType::F32 => launch!(f32, CUDA_DTYPE_F32),
            DType::F16 => launch!(half::f16, CUDA_DTYPE_F16),
            DType::BF16 => launch!(half::bf16, CUDA_DTYPE_BF16),
            dtype => candle_core::bail!("relative_sink_softmax: unsupported dtype {dtype:?}"),
        };
        Ok((out, logits_l.shape().clone()))
    }
}

/// Softmax over causal attention logits with a per-distance bias and a value-less sink logit.
///
/// `logits` is `[.., queries, keys]`, `rel` holds `[.., queries, extent]` f32 biases indexed by backward
/// distance, and `sinks` one f32 logit per query. Returns the key probabilities in the dtype of `logits`.
pub fn relative_sink_softmax(
    logits: &Tensor,
    rel: &Tensor,
    sinks: &Tensor,
    cfg: RelativeSinkSoftmax,
) -> Result<Tensor> {
    let dims = logits.dims();
    let (queries, keys) = (dims[dims.len() - 2], dims[dims.len() - 1]);
    let extent = rel.dim(candle_core::D::Minus1)?;
    let rows = logits.elem_count() / keys;
    if rel.elem_count() != rows * extent || sinks.elem_count() != rows {
        candle_core::bail!(
            "relative_sink_softmax: logits {:?} do not match rel {:?} and sinks {:?}",
            logits.shape(),
            rel.shape(),
            sinks.shape()
        );
    }
    logits.contiguous()?.apply_op3_no_bwd(
        &rel.contiguous()?,
        &sinks.contiguous()?,
        &Op {
            cfg,
            queries,
            keys,
            extent,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    fn reference(
        logits: &[f32],
        rel: &[f32],
        sinks: &[f32],
        dims: (usize, usize, usize),
        cfg: RelativeSinkSoftmax,
    ) -> Vec<f32> {
        let (queries, keys, extent) = dims;
        let mut out = vec![0f32; logits.len()];
        for row in 0..logits.len() / keys {
            let this = (cfg.first_distance + row % queries) as i64;
            let mut values = vec![f32::NEG_INFINITY; keys];
            for (key, value) in values.iter_mut().enumerate() {
                let distance = this - key as i64;
                if distance < 0 || cfg.window.is_some_and(|w| distance >= w as i64) {
                    continue;
                }
                let bias = rel
                    .get(row * extent + distance as usize)
                    .filter(|_| (distance as usize) < extent)
                    .copied()
                    .unwrap_or(0.0);
                *value = logits[row * keys + key] * cfg.scale + bias;
            }
            let total: f32 = values.iter().map(|v| v.exp()).sum::<f32>() + sinks[row].exp();
            for (key, value) in values.iter().enumerate() {
                out[row * keys + key] = value.exp() / total;
            }
        }
        out
    }

    fn check(device: &Device, window: Option<usize>) -> Result<()> {
        let (heads, queries, keys, extent) = (2, 5, 9, 4);
        let cfg = RelativeSinkSoftmax {
            scale: 0.5,
            first_distance: keys - queries,
            window,
        };
        let logits = Tensor::randn(0f32, 1.0, (1, heads, queries, keys), device)?;
        let rel = Tensor::randn(0f32, 1.0, (1, heads, queries, extent), device)?;
        let sinks = Tensor::randn(0f32, 1.0, (1, heads, queries, 1), device)?;
        let got = relative_sink_softmax(&logits, &rel, &sinks, cfg)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let want = reference(
            &logits.flatten_all()?.to_vec1()?,
            &rel.flatten_all()?.to_vec1()?,
            &sinks.flatten_all()?.to_vec1()?,
            (queries, keys, extent),
            cfg,
        );
        for (got, want) in got.iter().zip(&want) {
            assert!((got - want).abs() < 1e-5, "{got} != {want}");
        }
        Ok(())
    }

    #[test]
    fn cpu_matches_masked_softmax() -> Result<()> {
        check(&Device::Cpu, None)?;
        check(&Device::Cpu, Some(3))
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_matches_masked_softmax() -> Result<()> {
        let device = Device::new_cuda(0)?;
        check(&device, None)?;
        check(&device, Some(3))
    }
}
