use candle_core::{
    backend::BackendStorage, CpuStorage, CustomOp1, DType, Layout, Result, Shape, Tensor, WithDType,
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
    fn launch_softcap_swiglu(
        gate_up: *const std::ffi::c_void,
        out: *mut std::ffi::c_void,
        n: i64,
        gate_cap: f32,
        up_cap: f32,
        dtype: i32,
        stream: candle_core::cuda::cudarc::driver::sys::CUstream,
    ) -> i32;
}

struct SoftcapSwiglu {
    gate_cap: f32,
    up_cap: f32,
}

impl SoftcapSwiglu {
    fn apply(&self, gate: f32, up: f32) -> f32 {
        let silu = (gate / self.gate_cap).tanh() * self.gate_cap / (1.0 + (-gate).exp());
        silu * (up / self.up_cap).tanh() * self.up_cap
    }

    fn cpu<T: WithDType + Copy + Send + Sync>(&self, gate_up: &[T]) -> Vec<T> {
        gate_up
            .par_chunks_exact(2)
            .map(|pair| {
                T::from_f64(self.apply(pair[0].to_f64() as f32, pair[1].to_f64() as f32) as f64)
            })
            .collect()
    }
}

fn output_shape(layout: &Layout) -> Shape {
    let mut dims = layout.dims().to_vec();
    *dims
        .last_mut()
        .expect("softcap_swiglu input has a last dim") /= 2;
    Shape::from(dims)
}

fn contiguous_start(layout: &Layout) -> Result<usize> {
    match layout.contiguous_offsets() {
        Some((start, _)) => Ok(start),
        None => candle_core::bail!("softcap_swiglu: input must be contiguous"),
    }
}

impl CustomOp1 for SoftcapSwiglu {
    fn name(&self) -> &'static str {
        "softcap-swiglu"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        let start = contiguous_start(layout)?;
        let len = layout.shape().elem_count();
        macro_rules! run {
            ($ty:ty) => {
                <$ty>::to_cpu_storage_owned(
                    self.cpu(&storage.as_slice::<$ty>()?[start..start + len]),
                )
            };
        }
        let out = match storage.dtype() {
            DType::F32 => run!(f32),
            DType::F16 => run!(half::f16),
            DType::BF16 => run!(half::bf16),
            dtype => candle_core::bail!("softcap_swiglu: unsupported dtype {dtype:?}"),
        };
        Ok((out, output_shape(layout)))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(&self, storage: &CudaStorage, layout: &Layout) -> Result<(CudaStorage, Shape)> {
        let device = storage.device();
        let stream = device.cuda_stream();
        let start = contiguous_start(layout)?;
        let elems = layout.shape().elem_count() / 2;
        macro_rules! launch {
            ($ty:ty, $dtype:expr) => {{
                let input = storage.as_cuda_slice::<$ty>()?;
                // Every element is written by the kernel.
                let mut output = unsafe { device.alloc::<$ty>(elems)? };
                {
                    let (input_ptr, _input_guard) = slice_ptr_on_stream(input, start, &stream);
                    let (output_ptr, _output_guard) =
                        slice_ptr_mut_on_stream(&mut output, 0, &stream);
                    let status = unsafe {
                        launch_softcap_swiglu(
                            input_ptr as *const std::ffi::c_void,
                            output_ptr as *mut std::ffi::c_void,
                            elems as i64,
                            self.gate_cap,
                            self.up_cap,
                            $dtype,
                            stream.cu_stream(),
                        )
                    };
                    if status != 0 {
                        candle_core::bail!("softcap_swiglu launch failed with CUDA error {status}");
                    }
                }
                CudaStorage::wrap_cuda_slice(output, device.clone())
            }};
        }
        let out = match storage.dtype() {
            DType::F32 => launch!(f32, CUDA_DTYPE_F32),
            DType::F16 => launch!(half::f16, CUDA_DTYPE_F16),
            DType::BF16 => launch!(half::bf16, CUDA_DTYPE_BF16),
            dtype => candle_core::bail!("softcap_swiglu: unsupported dtype {dtype:?}"),
        };
        Ok((out, output_shape(layout)))
    }
}

/// SwiGLU with tanh soft caps over a last dim that alternates gate, up:
/// `softcap(gate) * sigmoid(gate) * softcap(up)`, halving the last dim.
pub fn softcap_swiglu(gate_up: &Tensor, gate_cap: f32, up_cap: f32) -> Result<Tensor> {
    gate_up
        .contiguous()?
        .apply_op1_no_bwd(&SoftcapSwiglu { gate_cap, up_cap })
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    fn check(device: &Device) -> Result<()> {
        let (gate_cap, up_cap) = (3.0f32, 5.0f32);
        let input = Tensor::randn(0f32, 4.0, (3, 2, 14), device)?;
        let got = softcap_swiglu(&input, gate_cap, up_cap)?;
        assert_eq!(got.dims(), &[3, 2, 7]);
        let pairs = input.reshape((3, 2, 7, 2))?;
        let gate = pairs.narrow(3, 0, 1)?.squeeze(3)?;
        let up = pairs.narrow(3, 1, 1)?.squeeze(3)?;
        let cap = |xs: &Tensor, cap: f32| (xs / cap as f64)?.tanh()? * cap as f64;
        let want = (cap(&gate, gate_cap)? * candle_nn::ops::sigmoid(&gate)? * cap(&up, up_cap)?)?;
        let diff = (got - want)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        assert!(diff < 1e-4, "max diff {diff}");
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
}
