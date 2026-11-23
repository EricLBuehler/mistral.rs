use candle_core::{CpuStorage, CustomOp1, DType, Layout, Result, Shape, Tensor, D};
use rayon::prelude::*;

#[cfg(feature = "cuda")]
use crate::utils::{slice_ptr_mut_on_stream, slice_ptr_on_stream};
#[cfg(any(feature = "cuda", feature = "metal"))]
use candle_core::backend::BackendStorage;
#[cfg(feature = "cuda")]
use candle_core::cuda::CudaStorage;

#[cfg(feature = "cuda")]
extern "C" {
    fn launch_l2_clip(
        xs: *const f32,
        out: *mut f32,
        rows: i64,
        cols: i32,
        threshold: f32,
        eps: f32,
        stream: candle_core::cuda::cudarc::driver::sys::CUstream,
    ) -> i32;
}

struct L2Clip {
    threshold: f32,
    eps: f32,
}

fn cols(layout: &Layout) -> usize {
    layout.dims()[layout.dims().len() - 1]
}

fn contiguous_start(layout: &Layout) -> Result<usize> {
    match layout.contiguous_offsets() {
        Some((start, _)) => Ok(start),
        None => candle_core::bail!("l2_clip: input must be contiguous"),
    }
}

impl CustomOp1 for L2Clip {
    fn name(&self) -> &'static str {
        "l2-clip"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        let start = contiguous_start(layout)?;
        let elems = layout.shape().elem_count();
        let mut out = storage.as_slice::<f32>()?[start..start + elems].to_vec();
        out.par_chunks_mut(cols(layout)).for_each(|row| {
            let norm = row.iter().map(|value| value * value).sum::<f32>().sqrt();
            let factor = (self.threshold / (norm + self.eps)).min(1.0);
            row.iter_mut().for_each(|value| *value *= factor);
        });
        Ok((CpuStorage::F32(out), layout.shape().clone()))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(&self, storage: &CudaStorage, layout: &Layout) -> Result<(CudaStorage, Shape)> {
        let device = storage.device();
        let stream = device.cuda_stream();
        let elems = layout.shape().elem_count();
        // Every element is written by the kernel.
        let mut output = unsafe { device.alloc::<f32>(elems)? };
        {
            let (input_ptr, _input_guard) = slice_ptr_on_stream(
                storage.as_cuda_slice::<f32>()?,
                contiguous_start(layout)?,
                &stream,
            );
            let (output_ptr, _output_guard) = slice_ptr_mut_on_stream(&mut output, 0, &stream);
            let status = unsafe {
                launch_l2_clip(
                    input_ptr as *const f32,
                    output_ptr as *mut f32,
                    (elems / cols(layout)) as i64,
                    cols(layout) as i32,
                    self.threshold,
                    self.eps,
                    stream.cu_stream(),
                )
            };
            if status != 0 {
                candle_core::bail!("l2_clip launch failed with CUDA error {status}");
            }
        }
        Ok((
            CudaStorage::wrap_cuda_slice(output, device.clone()),
            layout.shape().clone(),
        ))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        storage: &candle_core::MetalStorage,
        layout: &Layout,
    ) -> Result<(candle_core::MetalStorage, Shape)> {
        let elems = layout.shape().elem_count();
        let device = storage.device();
        let encoder = device.command_encoder()?;
        encoder.set_label("l2-clip");
        let output = device.new_buffer(elems, DType::F32, "l2-clip-output")?;
        crate::metal_kernels::call_l2_clip(
            device.device(),
            &encoder,
            crate::metal_kernels::Kernels::global(),
            crate::metal_kernels::L2ClipCall {
                xs: (
                    storage.buffer(),
                    contiguous_start(layout)? * DType::F32.size_in_bytes(),
                ),
                output: &output,
                rows: elems / cols(layout),
                cols: cols(layout) as u32,
                threshold: self.threshold,
                eps: self.eps,
            },
        )
        .map_err(candle_core::Error::wrap)?;
        Ok((
            candle_core::MetalStorage::new(output, device.clone(), elems, DType::F32),
            layout.shape().clone(),
        ))
    }
}

fn composed(xs: &Tensor, threshold: f64, eps: f64) -> Result<Tensor> {
    let norm = xs.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?;
    let factor = ((norm + eps)?.recip()? * threshold)?.minimum(1f32)?;
    xs.broadcast_mul(&factor)
}

/// Scales each row of the last dim to an L2 norm of at most `threshold`: `xs * min(1, threshold / (norm + eps))`.
pub fn l2_clip(xs: &Tensor, threshold: f64, eps: f64) -> Result<Tensor> {
    if xs.dtype() != DType::F32 {
        return composed(xs, threshold, eps);
    }
    xs.contiguous()?.apply_op1_no_bwd(&L2Clip {
        threshold: threshold as f32,
        eps: eps as f32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    fn check(device: &Device) -> Result<()> {
        for cols in [16, 128, 300] {
            let xs = Tensor::randn(0f32, 1.0, (2, 3, 5, cols), device)?;
            // Rows span both sides of the threshold.
            let gains = Tensor::new(&[0.01f32, 0.3, 1.0, 3.0, 30.0], device)?.reshape((5, 1))?;
            let xs = xs.broadcast_mul(&gains)?;
            let got = l2_clip(&xs, 4.0, 1e-6)?;
            let want = composed(&xs, 4.0, 1e-6)?;
            let diff = (got - want)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            assert!(diff < 1e-4, "max diff {diff}");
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
