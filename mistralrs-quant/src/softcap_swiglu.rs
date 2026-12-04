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
        width: i64,
        gate_cap: f32,
        up_cap: f32,
        dtype: i32,
        stream: candle_core::cuda::cudarc::driver::sys::CUstream,
    ) -> i32;
}

/// How gate and up values share the last dim of the input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateUpLayout {
    /// gate, up, gate, up, ...
    Interleaved,
    /// all gates, then all ups
    Split,
}

struct SoftcapSwiglu {
    gate_cap: f32,
    up_cap: f32,
    layout: GateUpLayout,
}

impl SoftcapSwiglu {
    fn apply(&self, gate: f32, up: f32) -> f32 {
        let silu = (gate / self.gate_cap).tanh() * self.gate_cap / (1.0 + (-gate).exp());
        silu * (up / self.up_cap).tanh() * self.up_cap
    }

    fn cpu<T: WithDType + Copy + Send + Sync>(&self, gate_up: &[T], width: usize) -> Vec<T> {
        let value = |gate: T, up: T| {
            T::from_f64(self.apply(gate.to_f64() as f32, up.to_f64() as f32) as f64)
        };
        match self.layout {
            GateUpLayout::Interleaved => gate_up
                .par_chunks_exact(2)
                .map(|pair| value(pair[0], pair[1]))
                .collect(),
            GateUpLayout::Split => gate_up
                .par_chunks_exact(2 * width)
                .flat_map_iter(|row| {
                    let (gates, ups) = row.split_at(width);
                    gates.iter().zip(ups).map(|(gate, up)| value(*gate, *up))
                })
                .collect(),
        }
    }

    // Kernel row width: 0 selects the interleaved layout.
    #[cfg(any(feature = "cuda", feature = "metal"))]
    fn kernel_width(&self, layout: &Layout) -> usize {
        match self.layout {
            GateUpLayout::Interleaved => 0,
            GateUpLayout::Split => half_width(layout),
        }
    }
}

fn half_width(layout: &Layout) -> usize {
    layout.dims()[layout.dims().len() - 1] / 2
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
                <$ty>::to_cpu_storage_owned(self.cpu(
                    &storage.as_slice::<$ty>()?[start..start + len],
                    half_width(layout),
                ))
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
                            self.kernel_width(layout) as i64,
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

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        storage: &candle_core::MetalStorage,
        layout: &Layout,
    ) -> Result<(candle_core::MetalStorage, Shape)> {
        let dtype = storage.dtype();
        let start = contiguous_start(layout)?;
        let elems = layout.shape().elem_count() / 2;
        let device = storage.device();
        let encoder = device.command_encoder()?;
        encoder.set_label("softcap-swiglu");
        let output = device.new_buffer(elems, dtype, "softcap-swiglu-output")?;
        crate::metal_kernels::call_softcap_swiglu(
            device.device(),
            &encoder,
            crate::metal_kernels::Kernels::global(),
            crate::metal_kernels::SoftcapSwigluCall {
                ty: dtype,
                gate_up: (storage.buffer(), start * dtype.size_in_bytes()),
                output: &output,
                elems,
                width: self.kernel_width(layout) as u32,
                gate_cap: self.gate_cap,
                up_cap: self.up_cap,
            },
        )
        .map_err(candle_core::Error::wrap)?;
        Ok((
            candle_core::MetalStorage::new(output, device.clone(), elems, dtype),
            output_shape(layout),
        ))
    }
}

/// SwiGLU with tanh soft caps over a last dim holding gate and up values:
/// `softcap(gate) * sigmoid(gate) * softcap(up)`, halving the last dim.
pub fn softcap_swiglu(
    gate_up: &Tensor,
    gate_cap: f32,
    up_cap: f32,
    layout: GateUpLayout,
) -> Result<Tensor> {
    gate_up.contiguous()?.apply_op1_no_bwd(&SoftcapSwiglu {
        gate_cap,
        up_cap,
        layout,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    fn check(device: &Device, layout: GateUpLayout) -> Result<()> {
        let (gate_cap, up_cap) = (3.0f32, 5.0f32);
        let input = Tensor::randn(0f32, 4.0, (3, 2, 14), device)?;
        let got = softcap_swiglu(&input, gate_cap, up_cap, layout)?;
        assert_eq!(got.dims(), &[3, 2, 7]);
        let (gate, up) = match layout {
            GateUpLayout::Interleaved => {
                let pairs = input.reshape((3, 2, 7, 2))?;
                (
                    pairs.narrow(3, 0, 1)?.squeeze(3)?,
                    pairs.narrow(3, 1, 1)?.squeeze(3)?,
                )
            }
            GateUpLayout::Split => (input.narrow(2, 0, 7)?, input.narrow(2, 7, 7)?),
        };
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
        check(&Device::Cpu, GateUpLayout::Interleaved)?;
        check(&Device::Cpu, GateUpLayout::Split)
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_matches_composed_ops() -> Result<()> {
        let device = Device::new_cuda(0)?;
        check(&device, GateUpLayout::Interleaved)?;
        check(&device, GateUpLayout::Split)
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_matches_composed_ops() -> Result<()> {
        let device = Device::new_metal(0)?;
        check(&device, GateUpLayout::Interleaved)?;
        check(&device, GateUpLayout::Split)
    }
}
