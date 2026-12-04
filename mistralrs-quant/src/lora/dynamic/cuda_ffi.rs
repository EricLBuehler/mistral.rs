use candle_core::cuda::cudarc::driver::sys::CUstream;

use super::cuda::DynamicLoraLaunch;

extern "C" {
    pub fn launch_dynamic_lora_f16(args: *const DynamicLoraLaunch, stream: CUstream) -> i32;

    pub fn launch_dynamic_lora_bf16(args: *const DynamicLoraLaunch, stream: CUstream) -> i32;

    pub fn launch_dynamic_lora_f32(args: *const DynamicLoraLaunch, stream: CUstream) -> i32;
}
