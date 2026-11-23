use candle_core::{CpuStorage, CustomOp3, DType, Layout, Result, Shape, Tensor, D};
use rayon::prelude::*;

#[cfg(feature = "cuda")]
use crate::utils::{slice_ptr_mut_on_stream, slice_ptr_on_stream};
#[cfg(any(feature = "cuda", feature = "metal"))]
use candle_core::backend::BackendStorage;
#[cfg(feature = "cuda")]
use candle_core::cuda::CudaStorage;

// The fused kernels read the weights once per row; past this the GEMM path reads less.
const FUSED_MAX_ROWS: usize = 2;
// The gate weights stay in the GPU cache, so re-reading them per row beats the composed launches for longer.
const CUDA_FUSED_MAX_ROWS: usize = 8;

fn fused_max_rows(device: &candle_core::Device) -> usize {
    if device.is_cuda() {
        CUDA_FUSED_MAX_ROWS
    } else {
        FUSED_MAX_ROWS
    }
}

#[cfg(feature = "cuda")]
extern "C" {
    fn launch_message_gate(
        hidden: *const f32,
        message: *const f32,
        weights: *const f32,
        low: *mut f32,
        out: *mut f32,
        rows: i64,
        width: i32,
        rank: i32,
        eps: f32,
        stream: candle_core::cuda::cudarc::driver::sys::CUstream,
    ) -> i32;
}

struct MessageGate {
    eps: f32,
}

struct Dims {
    rows: usize,
    width: usize,
    rank: usize,
}

impl Dims {
    fn new(hidden: &Layout, weights: &Layout) -> Self {
        let width = hidden.dims()[hidden.dims().len() - 1];
        Self {
            rows: hidden.shape().elem_count() / width,
            width,
            rank: weights.dims()[1],
        }
    }

    fn elems(&self) -> usize {
        self.rows * self.width
    }
}

fn contiguous_start(layout: &Layout) -> Result<usize> {
    match layout.contiguous_offsets() {
        Some((start, _)) => Ok(start),
        None => candle_core::bail!("message_gate: inputs must be contiguous"),
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

impl MessageGate {
    fn cpu_row(&self, out: &mut [f32], hidden: &[f32], message: &[f32], weights: &[f32]) {
        let width = hidden.len();
        let rank = weights.len() / (4 * width);
        let scale = |xs: &[f32]| (dot(xs, xs) / width as f32 + self.eps).sqrt().recip();
        let (hidden_scale, message_scale) = (scale(hidden), scale(message));
        let (down, expand) = weights.split_at(rank * 2 * width);
        let mut gates = vec![0f32; 2 * width];
        for (down, expand) in down
            .chunks_exact(2 * width)
            .zip(expand.chunks_exact(2 * width))
        {
            let low = dot(&down[..width], hidden) * hidden_scale
                + dot(&down[width..], message) * message_scale;
            for (gate, weight) in gates.iter_mut().zip(expand) {
                *gate += low * weight;
            }
        }
        for index in 0..width {
            out[index] = hidden[index] - gates[index].tanh() * hidden[index]
                + gates[width + index].tanh() * message[index];
        }
    }
}

impl CustomOp3 for MessageGate {
    fn name(&self) -> &'static str {
        "message-gate"
    }

    fn cpu_fwd(
        &self,
        hidden: &CpuStorage,
        hidden_l: &Layout,
        message: &CpuStorage,
        message_l: &Layout,
        weights: &CpuStorage,
        weights_l: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let dims = Dims::new(hidden_l, weights_l);
        let hidden = &hidden.as_slice::<f32>()?[contiguous_start(hidden_l)?..][..dims.elems()];
        let message = &message.as_slice::<f32>()?[contiguous_start(message_l)?..][..dims.elems()];
        let weights = &weights.as_slice::<f32>()?[contiguous_start(weights_l)?..]
            [..4 * dims.rank * dims.width];
        let mut out = vec![0f32; dims.elems()];
        out.par_chunks_mut(dims.width)
            .zip(
                hidden
                    .par_chunks(dims.width)
                    .zip(message.par_chunks(dims.width)),
            )
            .for_each(|(out, (hidden, message))| self.cpu_row(out, hidden, message, weights));
        Ok((CpuStorage::F32(out), hidden_l.shape().clone()))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        hidden: &CudaStorage,
        hidden_l: &Layout,
        message: &CudaStorage,
        message_l: &Layout,
        weights: &CudaStorage,
        weights_l: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let device = hidden.device();
        let stream = device.cuda_stream();
        let dims = Dims::new(hidden_l, weights_l);
        // Every element is written by the kernel.
        let mut output = unsafe { device.alloc::<f32>(dims.elems())? };
        let mut low = unsafe { device.alloc::<f32>(dims.rows * dims.rank)? };
        {
            let (hidden_ptr, _hidden_guard) = slice_ptr_on_stream(
                hidden.as_cuda_slice::<f32>()?,
                contiguous_start(hidden_l)?,
                &stream,
            );
            let (message_ptr, _message_guard) = slice_ptr_on_stream(
                message.as_cuda_slice::<f32>()?,
                contiguous_start(message_l)?,
                &stream,
            );
            let (weights_ptr, _weights_guard) = slice_ptr_on_stream(
                weights.as_cuda_slice::<f32>()?,
                contiguous_start(weights_l)?,
                &stream,
            );
            let (low_ptr, _low_guard) = slice_ptr_mut_on_stream(&mut low, 0, &stream);
            let (output_ptr, _output_guard) = slice_ptr_mut_on_stream(&mut output, 0, &stream);
            let status = unsafe {
                launch_message_gate(
                    hidden_ptr as *const f32,
                    message_ptr as *const f32,
                    weights_ptr as *const f32,
                    low_ptr as *mut f32,
                    output_ptr as *mut f32,
                    dims.rows as i64,
                    dims.width as i32,
                    dims.rank as i32,
                    self.eps,
                    stream.cu_stream(),
                )
            };
            if status != 0 {
                candle_core::bail!("message_gate launch failed with CUDA error {status}");
            }
        }
        Ok((
            CudaStorage::wrap_cuda_slice(output, device.clone()),
            hidden_l.shape().clone(),
        ))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        hidden: &candle_core::MetalStorage,
        hidden_l: &Layout,
        message: &candle_core::MetalStorage,
        message_l: &Layout,
        weights: &candle_core::MetalStorage,
        weights_l: &Layout,
    ) -> Result<(candle_core::MetalStorage, Shape)> {
        let dims = Dims::new(hidden_l, weights_l);
        let device = hidden.device();
        let encoder = device.command_encoder()?;
        encoder.set_label("message-gate");
        let output = device.new_buffer(dims.elems(), DType::F32, "message-gate-output")?;
        let low = device.new_buffer(dims.rows * dims.rank, DType::F32, "message-gate-low")?;
        let offset = |layout: &Layout| -> Result<usize> {
            Ok(contiguous_start(layout)? * DType::F32.size_in_bytes())
        };
        crate::metal_kernels::call_message_gate(
            device.device(),
            &encoder,
            crate::metal_kernels::Kernels::global(),
            crate::metal_kernels::MessageGateCall {
                hidden: (hidden.buffer(), offset(hidden_l)?),
                message: (message.buffer(), offset(message_l)?),
                weights: (weights.buffer(), offset(weights_l)?),
                low: &low,
                output: &output,
                rows: dims.rows,
                width: dims.width as u32,
                rank: dims.rank as u32,
                eps: self.eps,
            },
        )
        .map_err(candle_core::Error::wrap)?;
        Ok((
            candle_core::MetalStorage::new(output, device.clone(), dims.elems(), DType::F32),
            hidden_l.shape().clone(),
        ))
    }
}

fn composed(hidden: &Tensor, message: &Tensor, weights: &Tensor, eps: f64) -> Result<Tensor> {
    let width = hidden.dim(D::Minus1)?;
    let (hidden, message) = (hidden.to_dtype(DType::F32)?, message.to_dtype(DType::F32)?);
    let weights = weights.to_dtype(DType::F32)?;
    let ones = Tensor::ones(width, DType::F32, hidden.device())?;
    let normed = |xs: &Tensor| candle_nn::ops::rms_norm(&xs.contiguous()?, &ones, eps as f32);
    let pair = Tensor::cat(&[normed(&hidden)?, normed(&message)?], D::Minus1)?;
    let low_rank = pair.broadcast_matmul(&weights.get(0)?.t()?)?;
    let gates = low_rank.broadcast_matmul(&weights.get(1)?)?.tanh()?;
    let forget = gates.narrow(D::Minus1, 0, width)?;
    let gain = gates.narrow(D::Minus1, width, width)?;
    (&hidden - forget * &hidden)? + gain * message
}

/// `hidden - tanh(forget) * hidden + tanh(gain) * message`, the logits from `weights` [2, rank, 2 * width].
pub fn message_gate(
    hidden: &Tensor,
    message: &Tensor,
    weights: &Tensor,
    eps: f64,
) -> Result<Tensor> {
    let rows = hidden.elem_count() / hidden.dim(D::Minus1)?;
    let fused = rows <= fused_max_rows(hidden.device())
        && [hidden, message, weights]
            .iter()
            .all(|tensor| tensor.dtype() == DType::F32);
    if !fused {
        return composed(hidden, message, weights, eps);
    }
    hidden.contiguous()?.apply_op3_no_bwd(
        &message.contiguous()?,
        &weights.contiguous()?,
        &MessageGate { eps: eps as f32 },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    fn check(device: &Device) -> Result<()> {
        for rows in 1..=fused_max_rows(device) {
            for rank in [1, 7, 64, 300] {
                let hidden = Tensor::randn(0f32, 3.0, (rows, 1, 300), device)?;
                let message = Tensor::randn(0f32, 0.5, (rows, 1, 300), device)?;
                let weights = Tensor::randn(0f32, 0.05, (2, rank, 600), device)?;
                let got = message_gate(&hidden, &message, &weights, 1e-6)?;
                let want = composed(&hidden, &message, &weights, 1e-6)?;
                let diff = (got - want)?
                    .abs()?
                    .flatten_all()?
                    .max(0)?
                    .to_scalar::<f32>()?;
                assert!(diff < 1e-3, "rows {rows} rank {rank}: max diff {diff}");
            }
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
