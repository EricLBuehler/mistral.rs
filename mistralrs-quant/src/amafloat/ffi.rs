use candle_core::cuda::cudarc::driver::sys::CUstream;

extern "C" {
    pub(crate) fn amafloat_prepare_hgemv(k: i32, out_grid: *mut i32, out_max_smem: *mut i32)
        -> i32;

    pub(crate) fn launch_amafloat_hgemv(
        stream_words: *const u32,
        off: *const u32,
        lo: *const u8,
        lut: *const u16,
        x: *const u16,
        bias: *const u16,
        y: *mut u16,
        n: i32,
        k: i32,
        slices: i32,
        grid: i32,
        cuda_stream: CUstream,
    ) -> i32;

    pub(crate) fn launch_amafloat_dequant_bf16(
        stream_words: *const u32,
        off: *const u32,
        lo: *const u8,
        lut: *const u16,
        out: *mut u16,
        n: i32,
        k: i32,
        slices: i32,
        cuda_stream: CUstream,
    ) -> i32;

    pub(crate) fn launch_amafloat_gather_rows(
        stream_words: *const u32,
        off: *const u32,
        lo: *const u8,
        lut: *const u16,
        ids: *const u32,
        out: *mut u16,
        num_ids: i32,
        n: i32,
        k: i32,
        slices: i32,
        scale: f32,
        has_scale: bool,
        cuda_stream: CUstream,
    ) -> i32;
}
