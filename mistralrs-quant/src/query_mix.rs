use candle_core::{CpuStorage, CustomOp3, DType, Layout, Result, Shape, Tensor, D};
use rayon::prelude::*;

#[cfg(feature = "cuda")]
use crate::utils::{slice_ptr_mut_on_stream, slice_ptr_on_stream};
#[cfg(any(feature = "cuda", feature = "metal"))]
use candle_core::backend::BackendStorage;
#[cfg(feature = "cuda")]
use candle_core::cuda::CudaStorage;

// Sources per mix including the partial one; matches the accumulators of the CUDA and Metal kernels.
const MAX_SOURCES: usize = 16;

#[cfg(feature = "cuda")]
extern "C" {
    fn launch_query_mix(
        sources: *const f32,
        partial: *const f32,
        queries: *const f32,
        out: *mut f32,
        rows: i64,
        n_sources: i32,
        n_queries: i32,
        hidden: i32,
        scale: f32,
        eps: f32,
        stream: candle_core::cuda::cudarc::driver::sys::CUstream,
    ) -> i32;
}

// The first operand is ignored when `n_sources` is 0.
struct QueryMix {
    n_sources: usize,
    scale: f32,
    eps: f32,
}

struct Dims {
    rows: usize,
    sources: usize,
    queries: usize,
    hidden: usize,
}

impl Dims {
    fn out_elems(&self) -> usize {
        self.rows * self.queries * self.hidden
    }
}

fn contiguous_start(layout: &Layout) -> Result<usize> {
    match layout.contiguous_offsets() {
        Some((start, _)) => Ok(start),
        None => candle_core::bail!("query_mix: inputs must be contiguous"),
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

impl QueryMix {
    fn dims(&self, partial: &Layout, queries: &Layout) -> Dims {
        let hidden = partial.dims()[partial.dims().len() - 1];
        Dims {
            rows: partial.shape().elem_count() / hidden,
            sources: self.n_sources,
            queries: queries.dims()[0],
            hidden,
        }
    }

    fn output_shape(&self, partial: &Layout, queries: &Layout) -> Shape {
        let mut dims = partial.dims().to_vec();
        dims.insert(dims.len() - 1, queries.dims()[0]);
        Shape::from(dims)
    }

    fn cpu(&self, sources: &[f32], partial: &[f32], queries: &[f32], dims: &Dims) -> Vec<f32> {
        let mut out = vec![0f32; dims.out_elems()];
        out.par_chunks_mut(dims.hidden)
            .enumerate()
            .for_each(|(index, dst)| {
                let row = index / dims.queries;
                let blocks =
                    &sources[row * dims.sources * dims.hidden..][..dims.sources * dims.hidden];
                let partial = &partial[row * dims.hidden..][..dims.hidden];
                let query = &queries[(index % dims.queries) * dims.hidden..][..dims.hidden];
                let partial_scale = (dot(partial, partial) / dims.hidden as f32 + self.eps)
                    .sqrt()
                    .recip();
                let mut weights: Vec<f32> = blocks
                    .chunks_exact(dims.hidden)
                    .map(|block| dot(block, query) * self.scale)
                    .collect();
                weights.push(dot(partial, query) * partial_scale * self.scale);
                let peak = weights.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                weights
                    .iter_mut()
                    .for_each(|weight| *weight = (*weight - peak).exp());
                let total: f32 = weights.iter().sum();
                weights[dims.sources] *= partial_scale;
                let rows = blocks.chunks_exact(dims.hidden).chain([partial]);
                for (source, weight) in rows.zip(&weights) {
                    let weight = weight / total;
                    for (dst, value) in dst.iter_mut().zip(source) {
                        *dst += weight * value;
                    }
                }
            });
        out
    }
}

impl CustomOp3 for QueryMix {
    fn name(&self) -> &'static str {
        "query-mix"
    }

    fn cpu_fwd(
        &self,
        sources: &CpuStorage,
        sources_l: &Layout,
        partial: &CpuStorage,
        partial_l: &Layout,
        queries: &CpuStorage,
        queries_l: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let dims = self.dims(partial_l, queries_l);
        let sources = &sources.as_slice::<f32>()?[contiguous_start(sources_l)?..];
        let partial = &partial.as_slice::<f32>()?[contiguous_start(partial_l)?..];
        let queries = &queries.as_slice::<f32>()?[contiguous_start(queries_l)?..];
        Ok((
            CpuStorage::F32(self.cpu(sources, partial, queries, &dims)),
            self.output_shape(partial_l, queries_l),
        ))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        sources: &CudaStorage,
        sources_l: &Layout,
        partial: &CudaStorage,
        partial_l: &Layout,
        queries: &CudaStorage,
        queries_l: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let device = partial.device();
        let stream = device.cuda_stream();
        let dims = self.dims(partial_l, queries_l);
        // Every element is written by the kernel.
        let mut output = unsafe { device.alloc::<f32>(dims.out_elems())? };
        {
            let (sources_ptr, _sources_guard) = slice_ptr_on_stream(
                sources.as_cuda_slice::<f32>()?,
                contiguous_start(sources_l)?,
                &stream,
            );
            let (partial_ptr, _partial_guard) = slice_ptr_on_stream(
                partial.as_cuda_slice::<f32>()?,
                contiguous_start(partial_l)?,
                &stream,
            );
            let (queries_ptr, _queries_guard) = slice_ptr_on_stream(
                queries.as_cuda_slice::<f32>()?,
                contiguous_start(queries_l)?,
                &stream,
            );
            let (output_ptr, _output_guard) = slice_ptr_mut_on_stream(&mut output, 0, &stream);
            let status = unsafe {
                launch_query_mix(
                    sources_ptr as *const f32,
                    partial_ptr as *const f32,
                    queries_ptr as *const f32,
                    output_ptr as *mut f32,
                    dims.rows as i64,
                    dims.sources as i32,
                    dims.queries as i32,
                    dims.hidden as i32,
                    self.scale,
                    self.eps,
                    stream.cu_stream(),
                )
            };
            if status != 0 {
                candle_core::bail!("query_mix launch failed with CUDA error {status}");
            }
        }
        Ok((
            CudaStorage::wrap_cuda_slice(output, device.clone()),
            self.output_shape(partial_l, queries_l),
        ))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        sources: &candle_core::MetalStorage,
        sources_l: &Layout,
        partial: &candle_core::MetalStorage,
        partial_l: &Layout,
        queries: &candle_core::MetalStorage,
        queries_l: &Layout,
    ) -> Result<(candle_core::MetalStorage, Shape)> {
        let dims = self.dims(partial_l, queries_l);
        let device = partial.device();
        let encoder = device.command_encoder()?;
        encoder.set_label("query-mix");
        let output = device.new_buffer(dims.out_elems(), DType::F32, "query-mix-output")?;
        let offset = |layout: &Layout| -> Result<usize> {
            Ok(contiguous_start(layout)? * DType::F32.size_in_bytes())
        };
        crate::metal_kernels::call_query_mix(
            device.device(),
            &encoder,
            crate::metal_kernels::Kernels::global(),
            crate::metal_kernels::QueryMixCall {
                sources: (sources.buffer(), offset(sources_l)?),
                partial: (partial.buffer(), offset(partial_l)?),
                queries: (queries.buffer(), offset(queries_l)?),
                output: &output,
                rows: dims.rows,
                n_sources: dims.sources as u32,
                n_queries: dims.queries as u32,
                hidden: dims.hidden as u32,
                scale: self.scale,
                eps: self.eps,
            },
        )
        .map_err(candle_core::Error::wrap)?;
        Ok((
            candle_core::MetalStorage::new(output, device.clone(), dims.out_elems(), DType::F32),
            self.output_shape(partial_l, queries_l),
        ))
    }
}

fn composed(
    sources: Option<&Tensor>,
    partial: &Tensor,
    queries: &Tensor,
    scale: f64,
    eps: f64,
) -> Result<Tensor> {
    let partial = partial.to_dtype(DType::F32)?;
    let rms = (partial.sqr()?.mean_keepdim(D::Minus1)? + eps)?.sqrt()?;
    let partial = partial.broadcast_div(&rms)?.unsqueeze(D::Minus2)?;
    let stacked = match sources {
        Some(sources) => Tensor::cat(&[&sources.to_dtype(DType::F32)?, &partial], D::Minus2)?,
        None => partial,
    };
    let rank = stacked.rank();
    let queries = queries.to_dtype(DType::F32)?;
    let logits = (stacked.broadcast_matmul(&queries.t()?)? * scale)?;
    let weights = candle_nn::ops::softmax(&logits, rank - 2)?;
    weights.transpose(rank - 2, rank - 1)?.matmul(&stacked)
}

/// Softmax pooling by each query [q, hidden] over `sources` [.., n, hidden] plus RMS normalized `partial` [.., hidden].
pub fn query_mix(
    sources: Option<&Tensor>,
    partial: &Tensor,
    queries: &Tensor,
    scale: f64,
    eps: f64,
) -> Result<Tensor> {
    let n_sources = sources.map_or(Ok(0), |sources| sources.dim(D::Minus2))?;
    let fused = n_sources < MAX_SOURCES
        && sources
            .into_iter()
            .chain([partial, queries])
            .all(|tensor| tensor.dtype() == DType::F32);
    if !fused {
        return composed(sources, partial, queries, scale, eps);
    }
    let partial = partial.contiguous()?;
    let sources = match sources {
        Some(sources) => sources.contiguous()?,
        None => partial.clone(),
    };
    sources.apply_op3_no_bwd(
        &partial,
        &queries.contiguous()?,
        &QueryMix {
            n_sources,
            scale: scale as f32,
            eps: eps as f32,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    fn check(device: &Device) -> Result<()> {
        for (n_sources, n_queries) in [(0, 2), (1, 1), (4, 4), (MAX_SOURCES - 1, 3)] {
            let sources = Tensor::randn(0f32, 1.0, (2, 3, n_sources.max(1), 300), device)?;
            let sources = (n_sources > 0).then_some(&sources);
            let partial = Tensor::randn(0f32, 5.0, (2, 3, 300), device)?;
            let queries = Tensor::randn(0f32, 1.0, (n_queries, 300), device)?;
            let got = query_mix(sources, &partial, &queries, 0.25, 1e-5)?;
            assert_eq!(got.dims(), &[2, 3, n_queries, 300]);
            let want = composed(sources, &partial, &queries, 0.25, 1e-5)?;
            let diff = (got - want)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            assert!(diff < 1e-4, "{n_sources} sources: max diff {diff}");
        }
        Ok(())
    }

    #[test]
    fn cpu_matches_composed_ops() -> Result<()> {
        check(&Device::Cpu)
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_matches_composed_ops() -> Result<()> {
        check(&Device::new_cuda(0)?)
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_matches_composed_ops() -> Result<()> {
        check(&Device::new_metal(0)?)
    }
}
