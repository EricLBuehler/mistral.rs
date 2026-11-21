use candle_core::cuda::cudarc::driver::sys::CUstream;
use half::{bf16, f16};

use super::LoraSlotDescriptor;

extern "C" {
    pub fn launch_dynamic_lora_f16(
        input: *const f16,
        table: *const LoraSlotDescriptor,
        row_slots: *const u32,
        hidden: *mut f16,
        output: *mut f16,
        rows: i32,
        num_slots: i32,
        input_features: i32,
        output_features: i32,
        max_rank: i32,
        stream: CUstream,
    ) -> i32;

    pub fn launch_dynamic_lora_bf16(
        input: *const bf16,
        table: *const LoraSlotDescriptor,
        row_slots: *const u32,
        hidden: *mut bf16,
        output: *mut bf16,
        rows: i32,
        num_slots: i32,
        input_features: i32,
        output_features: i32,
        max_rank: i32,
        stream: CUstream,
    ) -> i32;
}
