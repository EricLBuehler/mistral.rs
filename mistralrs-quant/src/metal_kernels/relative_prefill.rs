use candle_core::DType;
use candle_metal_kernels::metal::{Buffer, ComputeCommandEncoder, Device};
use objc2_metal::MTLSize;

use super::{float_kernel_name, utils::EncoderProvider, Kernels, MetalKernelError};
use crate::relative_attention::{MetalPrefillParams, METAL_PREFILL_THREADS};

const PARAMS_INDEX: usize = 0;
const OUTPUT_INDEX: usize = 8;

pub struct PagedRelativePrefillCall<'a> {
    pub ty: DType,
    pub head_dim: usize,
    pub params: MetalPrefillParams,
    pub query: (&'a Buffer, usize),
    pub key_cache: (&'a Buffer, usize),
    pub value_cache: (&'a Buffer, usize),
    pub block_tables: (&'a Buffer, usize),
    pub plan: (&'a Buffer, usize),
    pub rel: (&'a Buffer, usize),
    pub sinks: (&'a Buffer, usize),
    pub output: &'a Buffer,
    /// Threadgroups along x: the plan blocks times the tiles of one block.
    pub tiles: usize,
}

pub fn call_paged_relative_prefill(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    call: PagedRelativePrefillCall<'_>,
) -> Result<(), MetalKernelError> {
    let name = format!(
        "{}_{}",
        float_kernel_name("paged_relative_prefill", call.ty)?,
        call.head_dim
    );
    let pipeline = kernels.load_pipeline(device, name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_bytes(PARAMS_INDEX, &call.params);
    let inputs = [
        call.query,
        call.key_cache,
        call.value_cache,
        call.block_tables,
        call.plan,
        call.rel,
        call.sinks,
    ];
    for (index, (buffer, offset)) in inputs.into_iter().enumerate() {
        encoder.set_input_buffer(PARAMS_INDEX + 1 + index, Some(buffer), offset);
    }
    encoder.set_output_buffer(OUTPUT_INDEX, Some(call.output), 0);
    encoder.dispatch_thread_groups(
        MTLSize {
            width: call.tiles,
            height: call.params.kv_heads as usize,
            depth: 1,
        },
        MTLSize {
            width: METAL_PREFILL_THREADS,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}
