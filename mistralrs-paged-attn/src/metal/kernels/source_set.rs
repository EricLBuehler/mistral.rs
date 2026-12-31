mistralrs_metal_compile::metal_source_set! {
    pub const PAGED_ATTENTION_METAL_SOURCE_SET;
    library_name: "mistralrs_paged_attention",
    source_dir: "src/metal/kernels",
    metal_sources: [
        "copy_blocks",
        "pagedattention",
        "paged_decode",
        "paged_decode_hnd",
        "paged_prefill",
        "reshape_and_cache",
        "kv_scale_update",
        "gather_kv_cache",
    ],
    header_sources: ["utils", "float8", "cache_constants", "paged_decode_common"],
    include_only_sources: [],
}
