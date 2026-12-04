use candle_metal_kernels::metal::{Buffer, ComputeCommandEncoder, Device};
use objc2_metal::MTLSize;

use super::{utils::EncoderProvider, Kernels, MetalKernelError};
use crate::routed_gemv::metal_abi::{
    MetalRoutedParams, METAL_ROUTED_BUFFERS, METAL_ROUTED_THREADS, METAL_SIMD_WIDTH,
};

const PARAMS_INDEX: usize = 0;
const OUTPUT_INDEX: usize = METAL_ROUTED_BUFFERS.len() - 1;
pub(crate) const INPUT_BUFFERS: usize = OUTPUT_INDEX - PARAMS_INDEX - 1;

pub(crate) struct RoutedQmvCall<'a> {
    pub name: &'a str,
    pub params: MetalRoutedParams,
    /// Packed weights, scales, affine offsets, bias, input and ids, each with its byte offset.
    pub inputs: [(&'a Buffer, usize); INPUT_BUFFERS],
    pub output: &'a Buffer,
    /// Threadgroups along x, each `METAL_ROUTED_GROUP_OUTPUTS` output rows of one route.
    pub tiles: usize,
}

pub(crate) fn call_routed_qmv(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    call: RoutedQmvCall<'_>,
) -> Result<(), MetalKernelError> {
    let pipeline = kernels.load_pipeline(device, call.name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_bytes(PARAMS_INDEX, &call.params);
    for (index, (buffer, offset)) in call.inputs.into_iter().enumerate() {
        encoder.set_input_buffer(PARAMS_INDEX + 1 + index, Some(buffer), offset);
    }
    encoder.set_output_buffer(OUTPUT_INDEX, Some(call.output), 0);
    encoder.dispatch_thread_groups(
        MTLSize {
            width: call.tiles,
            height: call.params.routes as usize,
            depth: 1,
        },
        MTLSize {
            width: METAL_SIMD_WIDTH,
            height: METAL_ROUTED_THREADS / METAL_SIMD_WIDTH,
            depth: 1,
        },
    );
    Ok(())
}
