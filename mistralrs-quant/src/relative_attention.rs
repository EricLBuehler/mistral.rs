use candle_core::{
    backend::BackendStorage, CpuStorage, CustomOp3, DType, Device, Layout, Result, Shape, Tensor,
    WithDType,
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
// Matches RELATIVE_ATTENTION_THREADS: keys per tile and the most head dims one block covers.
const PAGED_DECODE_THREADS: usize = 256;
const CUDA_KEY_CACHE_RANK: usize = 5;
const METAL_KEY_CACHE_RANK: usize = 4;

#[cfg(feature = "cuda")]
extern "C" {
    fn launch_relative_sink_softmax(
        logits: *const std::ffi::c_void,
        rel: *const f32,
        sinks: *const f32,
        out: *mut std::ffi::c_void,
        rows: i64,
        queries: i32,
        keys: i32,
        extent: i32,
        window: i32,
        first_distance: i32,
        scale: f32,
        dtype: i32,
        stream: candle_core::cuda::cudarc::driver::sys::CUstream,
    ) -> i32;
}

#[cfg(feature = "cuda")]
#[repr(C)]
#[derive(Clone, Copy)]
struct PagedDecodeParams {
    heads: i32,
    kv_heads: i32,
    head_dim: i32,
    block_size: i32,
    x: i32,
    max_blocks: i32,
    extent: i32,
    window: i32,
    tiles: i32,
    scale: f32,
}

#[cfg(feature = "cuda")]
extern "C" {
    fn launch_paged_relative_sink_decode(
        query: *const std::ffi::c_void,
        key_cache: *const std::ffi::c_void,
        value_cache: *const std::ffi::c_void,
        block_tables: *const u32,
        context_lens: *const u32,
        rel: *const f32,
        sinks: *const f32,
        partials: *mut f32,
        out: *mut std::ffi::c_void,
        rows: i64,
        params: PagedDecodeParams,
        dtype: i32,
        stream: candle_core::cuda::cudarc::driver::sys::CUstream,
    ) -> i32;
}

/// One decode query per sequence attending over a paged KV cache.
pub struct PagedRelativeSinkDecode<'a> {
    /// `[batch, heads, head_dim]`
    pub query: &'a Tensor,
    /// `[blocks, kv_heads, head_dim / x, block_size, x]` on CUDA, `[blocks, kv_heads, block_size, head_dim]` on Metal
    pub key_cache: &'a Tensor,
    /// `[blocks, kv_heads, head_dim, block_size]` on CUDA, `[blocks, kv_heads, block_size, head_dim]` on Metal
    pub value_cache: &'a Tensor,
    /// `[batch, max_blocks]` u32
    pub block_tables: &'a Tensor,
    /// `[batch]` u32, the query included
    pub context_lens: &'a Tensor,
    /// `[batch, heads, extent]` f32 biases by backward distance
    pub rel: &'a Tensor,
    /// `[batch, heads]` f32
    pub sinks: &'a Tensor,
    pub scale: f32,
    pub window: Option<usize>,
    /// Longest context in the batch.
    pub max_context: usize,
}

impl PagedRelativeSinkDecode<'_> {
    /// Whether the fused kernel covers these tensors; otherwise gather the cache and attend densely.
    pub fn supported(&self) -> bool {
        let dtype = self.query.dtype();
        let key_cache_rank = match self.query.device() {
            Device::Cuda(_) => CUDA_KEY_CACHE_RANK,
            Device::Metal(_) => METAL_KEY_CACHE_RANK,
            Device::Cpu => return false,
        };
        matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
            && self.key_cache.dtype() == dtype
            && self.value_cache.dtype() == dtype
            && self.key_cache.device().same_device(self.query.device())
            && self.key_cache.rank() == key_cache_rank
            && self
                .query
                .dim(2)
                .is_ok_and(|head_dim| head_dim <= PAGED_DECODE_THREADS)
    }

    /// Attention output `[batch, heads, head_dim]`.
    pub fn forward(&self) -> Result<Tensor> {
        match self.query.device() {
            #[cfg(feature = "cuda")]
            Device::Cuda(_) => self.forward_cuda(),
            #[cfg(feature = "metal")]
            Device::Metal(_) => self.forward_metal(),
            device => candle_core::bail!(
                "paged_relative_sink_decode has no kernel for {:?}",
                device.location()
            ),
        }
    }

    // Key tiles covering the longest attended span.
    #[cfg(any(feature = "cuda", feature = "metal"))]
    fn tiles(&self) -> usize {
        self.window
            .map_or(self.max_context, |w| w.min(self.max_context))
            .div_ceil(PAGED_DECODE_THREADS)
    }

    #[cfg(feature = "metal")]
    fn forward_metal(&self) -> Result<Tensor> {
        use candle_core::{MetalStorage, Storage};
        let (batch, heads, head_dim) = self.query.dims3()?;
        let (_, kv_heads, block_size, _) = self.key_cache.dims4()?;
        let (_, max_blocks) = self.block_tables.dims2()?;
        let extent = self.rel.dim(candle_core::D::Minus1)?;
        let tiles = self.tiles();
        let rows = batch * heads;
        let dtype = self.query.dtype();
        let query = self.query.contiguous()?;
        let rel = self.rel.contiguous()?;
        let sinks = self.sinks.contiguous()?;
        let tables = self.block_tables.contiguous()?;
        let lens = self.context_lens.contiguous()?;
        // Binds a buffer with its byte offset and keeps the storage lock alive.
        macro_rules! bind {
            ($buffer:ident, $tensor:expr) => {
                let (storage, layout) = $tensor.storage_and_layout();
                let Storage::Metal(storage) = &*storage else {
                    candle_core::bail!("paged_relative_sink_decode: tensors must live on Metal");
                };
                let $buffer = (
                    storage.buffer(),
                    layout.start_offset() * storage.dtype().size_in_bytes(),
                );
            };
        }
        bind!(query_buffer, query);
        bind!(key_buffer, self.key_cache);
        bind!(value_buffer, self.value_cache);
        bind!(tables_buffer, tables);
        bind!(lens_buffer, lens);
        bind!(rel_buffer, rel);
        bind!(sinks_buffer, sinks);
        let device = query.device().as_metal_device()?.clone();
        let partials = device.new_buffer(
            rows * tiles * (head_dim + 2),
            DType::F32,
            "paged-relative-sink-partials",
        )?;
        let output = device.new_buffer(rows * head_dim, dtype, "paged-relative-sink-output")?;
        let encoder = device.command_encoder()?;
        encoder.set_label("paged-relative-sink-decode");
        crate::metal_kernels::call_paged_relative_sink_decode(
            device.device(),
            &encoder,
            crate::metal_kernels::Kernels::global(),
            crate::metal_kernels::PagedRelativeSinkDecodeCall {
                ty: dtype,
                query: query_buffer,
                key_cache: key_buffer,
                value_cache: value_buffer,
                block_tables: tables_buffer,
                context_lens: lens_buffer,
                rel: rel_buffer,
                sinks: sinks_buffer,
                partials: &partials,
                output: &output,
                rows,
                heads: heads as u32,
                kv_heads: kv_heads as u32,
                head_dim: head_dim as u32,
                block_size: block_size as u32,
                max_blocks: max_blocks as u32,
                extent: extent as u32,
                window: self.window.unwrap_or(0) as u32,
                tiles: tiles as u32,
                scale: self.scale,
            },
        )
        .map_err(candle_core::Error::wrap)?;
        Ok(Tensor::from_storage(
            Storage::Metal(MetalStorage::new(
                output,
                device.clone(),
                rows * head_dim,
                dtype,
            )),
            (batch, heads, head_dim),
            candle_core::op::BackpropOp::none(),
            false,
        ))
    }

    #[cfg(feature = "cuda")]
    fn forward_cuda(&self) -> Result<Tensor> {
        use candle_core::Storage;
        let (batch, heads, head_dim) = self.query.dims3()?;
        let (_, kv_heads, _, block_size, x) = self.key_cache.dims5()?;
        let (_, max_blocks) = self.block_tables.dims2()?;
        let extent = self.rel.dim(candle_core::D::Minus1)?;
        let tiles = self.tiles();
        let rows = batch * heads;
        let query = self.query.contiguous()?;
        let rel = self.rel.contiguous()?;
        let sinks = self.sinks.contiguous()?;
        let tables = self.block_tables.contiguous()?;
        let lens = self.context_lens.contiguous()?;
        let dev = query.device().as_cuda_device()?.clone();
        let stream = dev.cuda_stream();
        let params = PagedDecodeParams {
            heads: heads as i32,
            kv_heads: kv_heads as i32,
            head_dim: head_dim as i32,
            block_size: block_size as i32,
            x: x as i32,
            max_blocks: max_blocks as i32,
            extent: extent as i32,
            window: self.window.unwrap_or(0) as i32,
            tiles: tiles as i32,
            scale: self.scale,
        };
        // Binds a device pointer and keeps its storage lock and stream guard alive.
        macro_rules! bind {
            ($ptr:ident, $tensor:expr, $ty:ty) => {
                let (storage, layout) = $tensor.storage_and_layout();
                let Storage::Cuda(storage) = &*storage else {
                    candle_core::bail!("paged_relative_sink_decode: tensors must live on CUDA");
                };
                let ($ptr, _guard) = slice_ptr_on_stream(
                    storage.as_cuda_slice::<$ty>()?,
                    layout.start_offset(),
                    &stream,
                );
            };
        }
        bind!(tables_ptr, tables, u32);
        bind!(lens_ptr, lens, u32);
        bind!(rel_ptr, rel, f32);
        bind!(sinks_ptr, sinks, f32);
        // Both buffers are fully written before they are read.
        let mut scratch = unsafe { dev.alloc::<f32>(rows * tiles * (head_dim + 2))? };
        macro_rules! launch {
            ($ty:ty, $dtype:expr) => {{
                bind!(query_ptr, query, $ty);
                bind!(key_ptr, self.key_cache, $ty);
                bind!(value_ptr, self.value_cache, $ty);
                let mut output = unsafe { dev.alloc::<$ty>(rows * head_dim)? };
                {
                    let (scratch_ptr, _scratch_guard) =
                        slice_ptr_mut_on_stream(&mut scratch, 0, &stream);
                    let (output_ptr, _output_guard) =
                        slice_ptr_mut_on_stream(&mut output, 0, &stream);
                    let status = unsafe {
                        launch_paged_relative_sink_decode(
                            query_ptr as *const std::ffi::c_void,
                            key_ptr as *const std::ffi::c_void,
                            value_ptr as *const std::ffi::c_void,
                            tables_ptr as *const u32,
                            lens_ptr as *const u32,
                            rel_ptr as *const f32,
                            sinks_ptr as *const f32,
                            scratch_ptr as *mut f32,
                            output_ptr as *mut std::ffi::c_void,
                            rows as i64,
                            params,
                            $dtype,
                            stream.cu_stream(),
                        )
                    };
                    if status != 0 {
                        candle_core::bail!(
                            "paged_relative_sink_decode launch failed with CUDA error {status}"
                        );
                    }
                }
                Storage::Cuda(CudaStorage::wrap_cuda_slice(output, dev.clone()))
            }};
        }
        let output = match query.dtype() {
            DType::F32 => launch!(f32, CUDA_DTYPE_F32),
            DType::F16 => launch!(half::f16, CUDA_DTYPE_F16),
            DType::BF16 => launch!(half::bf16, CUDA_DTYPE_BF16),
            dtype => candle_core::bail!("paged_relative_sink_decode: unsupported dtype {dtype:?}"),
        };
        Ok(Tensor::from_storage(
            output,
            (batch, heads, head_dim),
            candle_core::op::BackpropOp::none(),
            false,
        ))
    }
}

/// Rows of one paged prefill kernel block: its queries times the query heads sharing a kv head.
pub const PAGED_PREFILL_BLOCK_ROWS: usize = 64;
const PAGED_PREFILL_PLAN_FIELDS: usize = 4;
const STANDARD_KEY_CHUNK_BYTES: usize = 16;
// PAGED_RELATIVE_PREFILL_THREADS and PAGED_RELATIVE_PREFILL_ROWS of relative_attention.metal.
#[cfg(any(feature = "metal", test))]
pub(crate) const METAL_PREFILL_THREADS: usize = 128;
#[cfg(any(feature = "metal", test))]
const METAL_PREFILL_TILE_ROWS: usize = 32;
#[cfg(feature = "metal")]
const METAL_PREFILL_HEAD_DIMS: [usize; 2] = [64, 128];

/// `PagedRelativePrefillParams` of relative_attention.metal.
#[cfg(any(feature = "metal", test))]
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MetalPrefillParams {
    pub heads: u32,
    pub kv_heads: u32,
    pub block_size: u32,
    pub table_stride: u32,
    pub block_rows: u32,
    pub extent: u32,
    pub window: u32,
    pub has_sinks: u32,
    pub scale: f32,
}

#[cfg(any(feature = "metal", test))]
const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(size_of::<MetalPrefillParams>() == 36);
    assert!(offset_of!(MetalPrefillParams, heads) == 0);
    assert!(offset_of!(MetalPrefillParams, kv_heads) == 4);
    assert!(offset_of!(MetalPrefillParams, block_size) == 8);
    assert!(offset_of!(MetalPrefillParams, table_stride) == 12);
    assert!(offset_of!(MetalPrefillParams, block_rows) == 16);
    assert!(offset_of!(MetalPrefillParams, extent) == 20);
    assert!(offset_of!(MetalPrefillParams, window) == 24);
    assert!(offset_of!(MetalPrefillParams, has_sinks) == 28);
    assert!(offset_of!(MetalPrefillParams, scale) == 32);
    assert!(PAGED_PREFILL_BLOCK_ROWS.is_multiple_of(METAL_PREFILL_TILE_ROWS));
    assert!(size_of::<i32>() * PAGED_PREFILL_PLAN_FIELDS == 16);
};

/// How a paged KV cache orders the elements of one block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PagedKvLayout {
    /// Keys `[blocks, kv_heads, head_dim / x, block_size, x]`, values `[blocks, kv_heads, head_dim, block_size]`.
    Standard,
    /// Keys and values `[blocks, kv_heads, block_size, head_dim]`.
    Hnd,
}

impl PagedKvLayout {
    /// Key elements the standard layout packs per chunk.
    pub fn standard_key_chunk(dtype: DType) -> usize {
        STANDARD_KEY_CHUNK_BYTES / dtype.size_in_bytes()
    }

    /// The layout a key cache of this rank uses.
    pub fn of_key_cache(key_cache: &Tensor) -> Self {
        if key_cache.rank() == METAL_KEY_CACHE_RANK {
            Self::Hnd
        } else {
            Self::Standard
        }
    }
}

/// The new tokens of one sequence in a paged prefill batch.
#[derive(Clone, Copy, Debug)]
pub struct PagedPrefillSequence {
    /// Row of its first query in the `[tokens, ..]` operands.
    pub first_token: usize,
    pub queries: usize,
    /// Keys already cached ahead of the first query.
    pub context: usize,
    pub table_row: usize,
}

/// Query blocks of one prefill batch: build it once per forward and share it across layers.
pub struct PagedPrefillPlan {
    blocks: Tensor,
    block_queries: usize,
}

impl PagedPrefillPlan {
    /// `group` is the number of query heads per kv head of the layers this plan serves.
    pub fn new(sequences: &[PagedPrefillSequence], group: usize, device: &Device) -> Result<Self> {
        let block_queries = Self::block_queries_for(group);
        let mut rows = Vec::new();
        for sequence in sequences {
            for start in (0..sequence.queries).step_by(block_queries) {
                for field in [
                    sequence.first_token + start,
                    block_queries.min(sequence.queries - start),
                    sequence.context + start,
                    sequence.table_row,
                ] {
                    rows.push(i32::try_from(field).map_err(candle_core::Error::wrap)?);
                }
            }
        }
        let blocks = rows.len() / PAGED_PREFILL_PLAN_FIELDS;
        Ok(Self {
            blocks: Tensor::from_vec(rows, (blocks, PAGED_PREFILL_PLAN_FIELDS), device)?,
            block_queries,
        })
    }

    /// Queries per block for `group` query heads per kv head.
    pub fn block_queries_for(group: usize) -> usize {
        (PAGED_PREFILL_BLOCK_ROWS / group).max(1)
    }

    pub fn block_queries(&self) -> usize {
        self.block_queries
    }

    /// Whether any in-place prefill kernel exists for `device`; plans are only worth building then.
    pub fn available(device: &Device) -> bool {
        #[cfg(cuda_cutile)]
        if let Device::Cuda(dev) = device {
            return crate::cutile::jit_available(dev);
        }
        cfg!(feature = "metal") && device.is_metal()
    }

    // Threadgroups along x of the Metal kernel: every block splits into tiles of its rows.
    #[cfg(any(feature = "metal", test))]
    fn metal_tiles(&self) -> Result<usize> {
        Ok(self.blocks.dim(0)? * (PAGED_PREFILL_BLOCK_ROWS / METAL_PREFILL_TILE_ROWS))
    }

    /// `[blocks, 4]` i32 rows of first token, queries, first position and table row.
    pub fn blocks(&self) -> &Tensor {
        &self.blocks
    }
}

/// Prefill queries attending in place over a paged KV cache that already holds their own keys.
pub struct PagedPrefillAttention<'a> {
    /// `[tokens, heads, head_dim]`
    pub query: &'a Tensor,
    pub key_cache: &'a Tensor,
    pub value_cache: &'a Tensor,
    pub layout: PagedKvLayout,
    /// `[sequences, max_blocks]` u32
    pub block_tables: &'a Tensor,
    pub plan: &'a PagedPrefillPlan,
    /// `[tokens, heads, extent]` f32 biases by backward distance; farther keys get none
    pub rel: Option<&'a Tensor>,
    /// `[tokens, heads]` f32 logits that join the softmax denominator without a value
    pub sinks: Option<&'a Tensor>,
    pub scale: f32,
    /// Number of most recent positions a query may attend to, itself included.
    pub window: Option<usize>,
}

impl PagedPrefillAttention<'_> {
    /// Whether the fused kernel covers these tensors; otherwise gather the cache and attend densely.
    pub fn supported(&self) -> bool {
        #[cfg(cuda_cutile)]
        if let Device::Cuda(dev) = self.query.device() {
            return crate::cutile::paged_prefill_supported(self, dev);
        }
        #[cfg(feature = "metal")]
        if self.query.device().is_metal() {
            return self.metal_supported();
        }
        false
    }

    /// Attention output `[tokens, heads, head_dim]`; rows no plan block covers are unset.
    pub fn forward(&self) -> Result<Tensor> {
        #[cfg(cuda_cutile)]
        if let Device::Cuda(dev) = self.query.device() {
            return crate::cutile::cutile_paged_prefill(self, dev);
        }
        #[cfg(feature = "metal")]
        if self.query.device().is_metal() {
            return self.forward_metal();
        }
        candle_core::bail!(
            "paged_prefill_attention has no kernel for {:?}",
            self.query.device().location()
        )
    }

    #[cfg(any(feature = "metal", test))]
    fn metal_params(&self) -> Result<MetalPrefillParams> {
        let (_, heads, _) = self.query.dims3()?;
        let (_, kv_heads, block_size, _) = self.key_cache.dims4()?;
        let field = |value: usize| u32::try_from(value).map_err(candle_core::Error::wrap);
        Ok(MetalPrefillParams {
            heads: field(heads)?,
            kv_heads: field(kv_heads)?,
            block_size: field(block_size)?,
            table_stride: field(self.block_tables.dim(1)?)?,
            block_rows: field(PAGED_PREFILL_BLOCK_ROWS)?,
            extent: field(
                self.rel
                    .map_or(Ok(0), |rel| rel.dim(candle_core::D::Minus1))?,
            )?,
            window: field(self.window.unwrap_or(0))?,
            has_sinks: u32::from(self.sinks.is_some()),
            scale: self.scale,
        })
    }

    #[cfg(feature = "metal")]
    fn metal_supported(&self) -> bool {
        let (Ok((_, heads, head_dim)), Ok((_, kv_heads, _, value_dim))) =
            (self.query.dims3(), self.value_cache.dims4())
        else {
            return false;
        };
        let dtype = self.query.dtype();
        let group = heads / kv_heads.max(1);
        let on_device = |tensor: &Tensor| tensor.device().same_device(self.query.device());
        let f32_on_device = |tensor: Option<&Tensor>| {
            tensor.is_none_or(|t| t.dtype() == DType::F32 && on_device(t))
        };
        self.layout == PagedKvLayout::Hnd
            && matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
            && METAL_PREFILL_HEAD_DIMS.contains(&head_dim)
            && value_dim == head_dim
            && kv_heads > 0
            && heads == group * kv_heads
            && group <= PAGED_PREFILL_BLOCK_ROWS
            && self.plan.block_queries() == PagedPrefillPlan::block_queries_for(group)
            && self.key_cache.dims() == self.value_cache.dims()
            && self.key_cache.dtype() == dtype
            && self.value_cache.dtype() == dtype
            && self.block_tables.dtype() == DType::U32
            && self.block_tables.rank() == 2
            && f32_on_device(self.rel)
            && f32_on_device(self.sinks)
            && [
                self.key_cache,
                self.value_cache,
                self.block_tables,
                self.plan.blocks(),
            ]
            .into_iter()
            .all(on_device)
    }

    #[cfg(feature = "metal")]
    fn forward_metal(&self) -> Result<Tensor> {
        use candle_core::{MetalStorage, Storage};
        let (_, _, head_dim) = self.query.dims3()?;
        let dtype = self.query.dtype();
        let query = self.query.contiguous()?;
        let rel = self.rel.map(Tensor::contiguous).transpose()?;
        let sinks = self.sinks.map(Tensor::contiguous).transpose()?;
        let tables = self.block_tables.contiguous()?;
        // absent operands alias the query: a zero extent and has_sinks keep the kernel off them
        let rel = rel.as_ref().unwrap_or(&query);
        let sinks = sinks.as_ref().unwrap_or(&query);
        // Binds a buffer with its byte offset and keeps the storage lock alive.
        macro_rules! bind {
            ($buffer:ident, $tensor:expr) => {
                let (storage, layout) = $tensor.storage_and_layout();
                let Storage::Metal(storage) = &*storage else {
                    candle_core::bail!("paged_prefill_attention: tensors must live on Metal");
                };
                let $buffer = (
                    storage.buffer(),
                    layout.start_offset() * storage.dtype().size_in_bytes(),
                );
            };
        }
        bind!(query_buffer, query);
        bind!(key_buffer, self.key_cache);
        bind!(value_buffer, self.value_cache);
        bind!(tables_buffer, tables);
        bind!(plan_buffer, self.plan.blocks());
        bind!(rel_buffer, rel);
        bind!(sinks_buffer, sinks);
        let device = query.device().as_metal_device()?.clone();
        let elems = query.elem_count();
        let output = device.new_buffer(elems, dtype, "paged-relative-prefill-output")?;
        let tiles = self.plan.metal_tiles()?;
        if tiles > 0 {
            let encoder = device.command_encoder()?;
            encoder.set_label("paged-relative-prefill");
            crate::metal_kernels::call_paged_relative_prefill(
                device.device(),
                &encoder,
                crate::metal_kernels::Kernels::global(),
                crate::metal_kernels::PagedRelativePrefillCall {
                    ty: dtype,
                    head_dim,
                    params: self.metal_params()?,
                    query: query_buffer,
                    key_cache: key_buffer,
                    value_cache: value_buffer,
                    block_tables: tables_buffer,
                    plan: plan_buffer,
                    rel: rel_buffer,
                    sinks: sinks_buffer,
                    output: &output,
                    tiles,
                },
            )
            .map_err(candle_core::Error::wrap)?;
        }
        Ok(Tensor::from_storage(
            Storage::Metal(MetalStorage::new(output, device.clone(), elems, dtype)),
            query.shape().clone(),
            candle_core::op::BackpropOp::none(),
            false,
        ))
    }
}

/// Geometry of one attention block whose keys end at or after its queries.
#[derive(Clone, Copy, Debug)]
pub struct RelativeSinkSoftmax {
    /// Scale applied to the raw query-key products.
    pub scale: f32,
    /// Backward distance from the first query to the first key.
    pub first_distance: usize,
    /// Number of most recent positions a query may attend to, itself included.
    pub window: Option<usize>,
}

struct Op {
    cfg: RelativeSinkSoftmax,
    queries: usize,
    keys: usize,
    extent: usize,
}

impl Op {
    // Inclusive key range query `query` may attend to, and its distance to key 0.
    fn span(&self, query: usize) -> (usize, usize, usize) {
        let this = self.cfg.first_distance + query;
        let lo = self
            .cfg
            .window
            .map_or(0, |window| (this + 1).saturating_sub(window));
        (lo, this.min(self.keys - 1), this)
    }

    fn cpu<T: WithDType + Copy + Send + Sync>(
        &self,
        logits: &[T],
        rel: &[f32],
        sinks: &[f32],
    ) -> Vec<T> {
        let mut out = vec![T::from_f64(0.0); logits.len()];
        out.par_chunks_mut(self.keys)
            .enumerate()
            .for_each(|(row, out)| {
                let (lo, hi, this) = self.span(row % self.queries);
                let logits = &logits[row * self.keys..][..self.keys];
                let bias = &rel[row * self.extent..][..self.extent];
                let value = |key: usize| {
                    let raw = logits[key].to_f64() as f32 * self.cfg.scale;
                    raw + bias.get(this - key).copied().unwrap_or(0.0)
                };
                let sink = sinks[row];
                let maximum = (lo..=hi).map(value).fold(sink, f32::max);
                let total = (lo..=hi)
                    .map(|key| (value(key) - maximum).exp())
                    .sum::<f32>()
                    + (sink - maximum).exp();
                for (key, prob) in out.iter_mut().enumerate().take(hi + 1).skip(lo) {
                    *prob = T::from_f64(((value(key) - maximum).exp() / total) as f64);
                }
            });
        out
    }
}

fn contiguous_start(layout: &Layout, name: &str) -> Result<usize> {
    match layout.contiguous_offsets() {
        Some((start, _)) => Ok(start),
        None => candle_core::bail!("relative_sink_softmax: {name} must be contiguous"),
    }
}

impl CustomOp3 for Op {
    fn name(&self) -> &'static str {
        "relative-sink-softmax"
    }

    fn cpu_fwd(
        &self,
        logits: &CpuStorage,
        logits_l: &Layout,
        rel: &CpuStorage,
        rel_l: &Layout,
        sinks: &CpuStorage,
        sinks_l: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let rel = &rel.as_slice::<f32>()?[contiguous_start(rel_l, "rel")?..];
        let sinks = &sinks.as_slice::<f32>()?[contiguous_start(sinks_l, "sinks")?..];
        let start = contiguous_start(logits_l, "logits")?;
        let len = logits_l.shape().elem_count();
        macro_rules! run {
            ($ty:ty) => {
                <$ty>::to_cpu_storage_owned(self.cpu(
                    &logits.as_slice::<$ty>()?[start..start + len],
                    rel,
                    sinks,
                ))
            };
        }
        let out = match logits.dtype() {
            DType::F32 => run!(f32),
            DType::F16 => run!(half::f16),
            DType::BF16 => run!(half::bf16),
            dtype => candle_core::bail!("relative_sink_softmax: unsupported dtype {dtype:?}"),
        };
        Ok((out, logits_l.shape().clone()))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        logits: &CudaStorage,
        logits_l: &Layout,
        rel: &CudaStorage,
        rel_l: &Layout,
        sinks: &CudaStorage,
        sinks_l: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let device = logits.device();
        let stream = device.cuda_stream();
        let elems = logits_l.shape().elem_count();
        let rows = elems / self.keys;
        let (rel_ptr, _rel_guard) = slice_ptr_on_stream(
            rel.as_cuda_slice::<f32>()?,
            contiguous_start(rel_l, "rel")?,
            &stream,
        );
        let (sinks_ptr, _sinks_guard) = slice_ptr_on_stream(
            sinks.as_cuda_slice::<f32>()?,
            contiguous_start(sinks_l, "sinks")?,
            &stream,
        );
        let start = contiguous_start(logits_l, "logits")?;
        macro_rules! launch {
            ($ty:ty, $dtype:expr) => {{
                let input = logits.as_cuda_slice::<$ty>()?;
                // Every element is written by the kernel.
                let mut output = unsafe { device.alloc::<$ty>(elems)? };
                {
                    let (input_ptr, _input_guard) = slice_ptr_on_stream(input, start, &stream);
                    let (output_ptr, _output_guard) =
                        slice_ptr_mut_on_stream(&mut output, 0, &stream);
                    let status = unsafe {
                        launch_relative_sink_softmax(
                            input_ptr as *const std::ffi::c_void,
                            rel_ptr as *const f32,
                            sinks_ptr as *const f32,
                            output_ptr as *mut std::ffi::c_void,
                            rows as i64,
                            self.queries as i32,
                            self.keys as i32,
                            self.extent as i32,
                            self.cfg.window.unwrap_or(0) as i32,
                            self.cfg.first_distance as i32,
                            self.cfg.scale,
                            $dtype,
                            stream.cu_stream(),
                        )
                    };
                    if status != 0 {
                        candle_core::bail!(
                            "relative_sink_softmax launch failed with CUDA error {status}"
                        );
                    }
                }
                CudaStorage::wrap_cuda_slice(output, device.clone())
            }};
        }
        let out = match logits.dtype() {
            DType::F32 => launch!(f32, CUDA_DTYPE_F32),
            DType::F16 => launch!(half::f16, CUDA_DTYPE_F16),
            DType::BF16 => launch!(half::bf16, CUDA_DTYPE_BF16),
            dtype => candle_core::bail!("relative_sink_softmax: unsupported dtype {dtype:?}"),
        };
        Ok((out, logits_l.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        logits: &candle_core::MetalStorage,
        logits_l: &Layout,
        rel: &candle_core::MetalStorage,
        rel_l: &Layout,
        sinks: &candle_core::MetalStorage,
        sinks_l: &Layout,
    ) -> Result<(candle_core::MetalStorage, Shape)> {
        let dtype = logits.dtype();
        let elems = logits_l.shape().elem_count();
        let float_bytes = DType::F32.size_in_bytes();
        let device = logits.device();
        let encoder = device.command_encoder()?;
        encoder.set_label("relative-sink-softmax");
        let output = device.new_buffer(elems, dtype, "relative-sink-softmax-output")?;
        crate::metal_kernels::call_relative_sink_softmax(
            device.device(),
            &encoder,
            crate::metal_kernels::Kernels::global(),
            crate::metal_kernels::RelativeSinkSoftmaxCall {
                ty: dtype,
                logits: (
                    logits.buffer(),
                    contiguous_start(logits_l, "logits")? * dtype.size_in_bytes(),
                ),
                rel: (rel.buffer(), contiguous_start(rel_l, "rel")? * float_bytes),
                sinks: (
                    sinks.buffer(),
                    contiguous_start(sinks_l, "sinks")? * float_bytes,
                ),
                output: &output,
                rows: elems / self.keys,
                queries: self.queries as u32,
                keys: self.keys as u32,
                extent: self.extent as u32,
                window: self.cfg.window.unwrap_or(0) as u32,
                first_distance: self.cfg.first_distance as u32,
                scale: self.cfg.scale,
            },
        )
        .map_err(candle_core::Error::wrap)?;
        Ok((
            candle_core::MetalStorage::new(output, device.clone(), elems, dtype),
            logits_l.shape().clone(),
        ))
    }
}

/// Softmax over causal attention logits with a per-distance bias and a value-less sink logit.
///
/// `logits` is `[.., queries, keys]`, `rel` holds `[.., queries, extent]` f32 biases indexed by backward
/// distance, and `sinks` one f32 logit per query. Returns the key probabilities in the dtype of `logits`.
pub fn relative_sink_softmax(
    logits: &Tensor,
    rel: &Tensor,
    sinks: &Tensor,
    cfg: RelativeSinkSoftmax,
) -> Result<Tensor> {
    let dims = logits.dims();
    let (queries, keys) = (dims[dims.len() - 2], dims[dims.len() - 1]);
    let extent = rel.dim(candle_core::D::Minus1)?;
    let rows = logits.elem_count() / keys;
    if rel.elem_count() != rows * extent || sinks.elem_count() != rows {
        candle_core::bail!(
            "relative_sink_softmax: logits {:?} do not match rel {:?} and sinks {:?}",
            logits.shape(),
            rel.shape(),
            sinks.shape()
        );
    }
    logits.contiguous()?.apply_op3_no_bwd(
        &rel.contiguous()?,
        &sinks.contiguous()?,
        &Op {
            cfg,
            queries,
            keys,
            extent,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    fn reference(
        logits: &[f32],
        rel: &[f32],
        sinks: &[f32],
        dims: (usize, usize, usize),
        cfg: RelativeSinkSoftmax,
    ) -> Vec<f32> {
        let (queries, keys, extent) = dims;
        let mut out = vec![0f32; logits.len()];
        for row in 0..logits.len() / keys {
            let this = (cfg.first_distance + row % queries) as i64;
            let mut values = vec![f32::NEG_INFINITY; keys];
            for (key, value) in values.iter_mut().enumerate() {
                let distance = this - key as i64;
                if distance < 0 || cfg.window.is_some_and(|w| distance >= w as i64) {
                    continue;
                }
                let bias = rel
                    .get(row * extent + distance as usize)
                    .filter(|_| (distance as usize) < extent)
                    .copied()
                    .unwrap_or(0.0);
                *value = logits[row * keys + key] * cfg.scale + bias;
            }
            let total: f32 = values.iter().map(|v| v.exp()).sum::<f32>() + sinks[row].exp();
            for (key, value) in values.iter().enumerate() {
                out[row * keys + key] = value.exp() / total;
            }
        }
        out
    }

    fn check(device: &Device, window: Option<usize>) -> Result<()> {
        let (heads, queries, keys, extent) = (2, 5, 9, 4);
        let cfg = RelativeSinkSoftmax {
            scale: 0.5,
            first_distance: keys - queries,
            window,
        };
        let logits = Tensor::randn(0f32, 1.0, (1, heads, queries, keys), device)?;
        let rel = Tensor::randn(0f32, 1.0, (1, heads, queries, extent), device)?;
        let sinks = Tensor::randn(0f32, 1.0, (1, heads, queries, 1), device)?;
        let got = relative_sink_softmax(&logits, &rel, &sinks, cfg)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let want = reference(
            &logits.flatten_all()?.to_vec1()?,
            &rel.flatten_all()?.to_vec1()?,
            &sinks.flatten_all()?.to_vec1()?,
            (queries, keys, extent),
            cfg,
        );
        for (got, want) in got.iter().zip(&want) {
            assert!((got - want).abs() < 1e-5, "{got} != {want}");
        }
        Ok(())
    }

    #[test]
    fn cpu_matches_masked_softmax() -> Result<()> {
        check(&Device::Cpu, None)?;
        check(&Device::Cpu, Some(3))
    }

    #[cfg(any(feature = "cuda", feature = "metal"))]
    fn to_vec4(tensor: &Tensor) -> Result<Vec<Vec<Vec<Vec<f32>>>>> {
        (0..tensor.dim(0)?)
            .map(|i| tensor.get(i)?.to_vec3::<f32>())
            .collect()
    }

    #[cfg(any(feature = "cuda", feature = "metal"))]
    fn check_paged_decode(device: &Device, window: Option<usize>) -> Result<()> {
        let (heads, kv_heads, head_dim, block_size, x, extent) = (4, 2, 32, 16, 4, 6);
        // tables longer than either context leave whole key tiles empty
        let (blocks, max_blocks) = (64u32, 60u32);
        let contexts = [600usize, 300];
        let tables: Vec<Vec<u32>> = [(7, 3), (5, 1)]
            .iter()
            .map(|(step, first)| {
                (0..max_blocks)
                    .map(|i| (i * step + first) % blocks)
                    .collect()
            })
            .collect();
        let blocks = blocks as usize;
        let batch = contexts.len();
        let keys = Tensor::randn(0f32, 1.0, (blocks, kv_heads, head_dim, block_size), device)?;
        let values = Tensor::randn(0f32, 1.0, (blocks, kv_heads, head_dim, block_size), device)?;
        let (key_cache, value_cache) = if device.is_metal() {
            (
                keys.transpose(2, 3)?.contiguous()?,
                values.transpose(2, 3)?.contiguous()?,
            )
        } else {
            let key_cache = keys
                .reshape((blocks, kv_heads, head_dim / x, x, block_size))?
                .transpose(3, 4)?
                .contiguous()?;
            (key_cache, values.clone())
        };
        let query = Tensor::randn(0f32, 1.0, (batch, heads, head_dim), device)?;
        let rel = Tensor::randn(0f32, 1.0, (batch, heads, extent), device)?;
        let sinks = Tensor::randn(0f32, 1.0, (batch, heads), device)?;
        let scale = 0.25;
        let got = PagedRelativeSinkDecode {
            query: &query,
            key_cache: &key_cache,
            value_cache: &value_cache,
            block_tables: &Tensor::new(tables.clone(), device)?,
            context_lens: &Tensor::new(&[600u32, 300], device)?,
            rel: &rel,
            sinks: &sinks,
            scale,
            window,
            max_context: max_blocks as usize * block_size,
        }
        .forward()?
        .to_vec3::<f32>()?;
        let keys = to_vec4(&keys)?;
        let values = to_vec4(&values)?;
        let query = query.to_vec3::<f32>()?;
        let rel = rel.to_vec3::<f32>()?;
        let sinks = sinks.to_vec2::<f32>()?;
        for (seq, &context) in contexts.iter().enumerate() {
            for head in 0..heads {
                let kv_head = head / (heads / kv_heads);
                let lo = window.map_or(0, |w| context.saturating_sub(w));
                let cell = |cache: &Vec<Vec<Vec<Vec<f32>>>>, key: usize, dim: usize| {
                    cache[tables[seq][key / block_size] as usize][kv_head][dim][key % block_size]
                };
                let logits: Vec<f32> = (lo..context)
                    .map(|key| {
                        let dot: f32 = (0..head_dim)
                            .map(|dim| query[seq][head][dim] * cell(&keys, key, dim))
                            .sum();
                        let distance = context - 1 - key;
                        dot * scale + rel[seq][head].get(distance).copied().unwrap_or(0.0)
                    })
                    .collect();
                let total: f32 =
                    logits.iter().map(|v| v.exp()).sum::<f32>() + sinks[seq][head].exp();
                for dim in 0..head_dim {
                    let want: f32 = logits
                        .iter()
                        .enumerate()
                        .map(|(i, v)| v.exp() / total * cell(&values, lo + i, dim))
                        .sum();
                    let got = got[seq][head][dim];
                    assert!((got - want).abs() < 1e-4, "{got} != {want}");
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_paged_decode_matches_dense_attention() -> Result<()> {
        let device = Device::new_cuda(0)?;
        check_paged_decode(&device, None)?;
        check_paged_decode(&device, Some(300))
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_paged_decode_matches_dense_attention() -> Result<()> {
        let device = Device::new_metal(0)?;
        check_paged_decode(&device, None)?;
        check_paged_decode(&device, Some(300))
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_matches_masked_softmax() -> Result<()> {
        let device = Device::new_metal(0)?;
        check(&device, None)?;
        check(&device, Some(3))
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_matches_masked_softmax() -> Result<()> {
        let device = Device::new_cuda(0)?;
        check(&device, None)?;
        check(&device, Some(3))
    }

    const METAL_SHADER: &str = include_str!("metal_kernels/relative_attention.metal");
    const MODEL_SEQUENCES: [(usize, usize); 3] = [(37, 0), (37, 96), (21, 1501)];

    fn shader_define(name: &str) -> usize {
        METAL_SHADER
            .lines()
            .find_map(|line| {
                let value = line.strip_prefix("#define ")?.strip_prefix(name)?;
                value.trim().parse().ok()
            })
            .unwrap()
    }

    #[test]
    fn metal_prefill_shader_matches_host() {
        assert_eq!(
            shader_define("PAGED_RELATIVE_PREFILL_THREADS"),
            METAL_PREFILL_THREADS
        );
        assert_eq!(
            shader_define("PAGED_RELATIVE_PREFILL_ROWS"),
            METAL_PREFILL_TILE_ROWS
        );
        let (_, body) = METAL_SHADER
            .split_once("struct PagedRelativePrefillParams {")
            .unwrap();
        let fields: Vec<&str> = body
            .split_once('}')
            .unwrap()
            .0
            .split(';')
            .map(str::trim)
            .filter(|field| !field.is_empty())
            .collect();
        assert_eq!(
            fields,
            [
                "uint heads",
                "uint kv_heads",
                "uint block_size",
                "uint table_stride",
                "uint block_rows",
                "uint extent",
                "uint window",
                "uint has_sinks",
                "float scale",
            ]
        );
    }

    #[test]
    fn metal_prefill_layout() -> Result<()> {
        let device = Device::Cpu;
        let (heads, kv_heads, head_dim, block_size, max_blocks, extent) =
            (24, 8, 128, 32, 51, 1024);
        let stride = 37;
        let sequences: Vec<PagedPrefillSequence> = MODEL_SEQUENCES
            .iter()
            .enumerate()
            .map(|(seq, &(queries, context))| PagedPrefillSequence {
                first_token: seq * stride,
                queries,
                context,
                table_row: seq,
            })
            .collect();
        let plan = PagedPrefillPlan::new(&sequences, heads / kv_heads, &device)?;
        assert_eq!(
            plan.blocks().to_vec2::<i32>()?,
            [
                [0, 21, 0, 0],
                [21, 16, 21, 0],
                [37, 21, 96, 1],
                [58, 16, 117, 1],
                [74, 21, 1501, 2],
            ]
        );
        assert_eq!(plan.metal_tiles()?, 10);
        let tokens = sequences.len() * stride;
        let cache = Tensor::zeros((1, kv_heads, block_size, head_dim), DType::BF16, &device)?;
        assert_eq!(PagedKvLayout::of_key_cache(&cache), PagedKvLayout::Hnd);
        let rel = Tensor::zeros((tokens, heads, extent), DType::F32, &device)?;
        let sinks = Tensor::zeros((tokens, heads), DType::F32, &device)?;
        let attention = PagedPrefillAttention {
            query: &Tensor::zeros((tokens, heads, head_dim), DType::BF16, &device)?,
            key_cache: &cache,
            value_cache: &cache,
            layout: PagedKvLayout::Hnd,
            block_tables: &Tensor::zeros((sequences.len(), max_blocks), DType::U32, &device)?,
            plan: &plan,
            rel: Some(&rel),
            sinks: Some(&sinks),
            scale: 0.11,
            window: None,
        };
        assert_eq!(
            attention.metal_params()?,
            MetalPrefillParams {
                heads: 24,
                kv_heads: 8,
                block_size: 32,
                table_stride: 51,
                block_rows: 64,
                extent: 1024,
                window: 0,
                has_sinks: 1,
                scale: 0.11,
            }
        );
        let plain = PagedPrefillAttention {
            rel: None,
            sinks: None,
            window: Some(1024),
            ..attention
        };
        let params = plain.metal_params()?;
        assert_eq!(
            (params.extent, params.has_sinks, params.window),
            (0, 0, 1024)
        );
        Ok(())
    }

    #[cfg(feature = "metal")]
    mod metal_paged_prefill {
        use super::*;
        use crate::paged_prefill_reference::{check, Geometry};

        const DTYPES: [DType; 3] = [DType::BF16, DType::F16, DType::F32];

        fn model(dtype: DType, window: Option<usize>) -> Geometry {
            Geometry {
                dtype,
                heads: 24,
                kv_heads: 8,
                head_dim: 128,
                block_size: 32,
                layout: PagedKvLayout::Hnd,
                window,
                extent: 1024,
                sinks: true,
            }
        }

        #[test]
        fn full_attention_matches_reference() -> Result<()> {
            let device = Device::new_metal(0)?;
            for dtype in DTYPES {
                check(&device, model(dtype, None), &[(37, 0)], 1)?;
                check(&device, model(dtype, None), &[(53, 96)], 2)?;
                check(&device, model(dtype, None), &MODEL_SEQUENCES, 3)?;
                check(&device, model(dtype, None), &[(1, 0), (1, 255)], 14)?;
            }
            Ok(())
        }

        #[test]
        fn sliding_window_matches_reference() -> Result<()> {
            let device = Device::new_metal(0)?;
            for dtype in DTYPES {
                let sliding = model(dtype, Some(1024));
                check(&device, sliding, &[(37, 0)], 4)?;
                check(&device, sliding, &[(45, 3000), (45, 64), (13, 999)], 5)?;
                check(&device, sliding, &[(1100, 517)], 6)?;
                check(&device, sliding, &[(64, 1024), (32, 2048)], 15)?;
            }
            Ok(())
        }

        #[test]
        fn plain_causal_attention_matches_reference() -> Result<()> {
            let device = Device::new_metal(0)?;
            let plain = Geometry {
                extent: 0,
                sinks: false,
                ..model(DType::BF16, None)
            };
            check(&device, plain, &[(33, 0), (33, 77)], 7)?;
            let windowed = Geometry {
                window: Some(40),
                ..plain
            };
            check(&device, windowed, &[(51, 0), (51, 333), (7, 64)], 8)
        }

        #[test]
        fn other_head_groups_match_reference() -> Result<()> {
            let device = Device::new_metal(0)?;
            let pairs = Geometry {
                dtype: DType::BF16,
                heads: 8,
                kv_heads: 4,
                head_dim: 64,
                block_size: 16,
                layout: PagedKvLayout::Hnd,
                window: Some(100),
                extent: 50,
                sinks: false,
            };
            check(&device, pairs, &[(29, 0), (29, 211), (5, 48)], 9)?;
            let ungrouped = Geometry {
                dtype: DType::F16,
                heads: 4,
                kv_heads: 4,
                head_dim: 128,
                block_size: 32,
                layout: PagedKvLayout::Hnd,
                window: None,
                extent: 0,
                sinks: true,
            };
            check(&device, ungrouped, &[(19, 0), (19, 130)], 10)?;
            let biased = Geometry {
                extent: 300,
                block_size: 64,
                ..ungrouped
            };
            check(&device, biased, &[(67, 201)], 11)?;
            let fives = Geometry {
                heads: 10,
                kv_heads: 2,
                window: Some(77),
                extent: 33,
                sinks: true,
                ..pairs
            };
            check(&device, fives, &[(27, 0), (41, 190)], 16)?;
            let single_kv_head = Geometry {
                dtype: DType::F16,
                heads: 64,
                kv_heads: 1,
                window: None,
                extent: 9,
                sinks: true,
                ..pairs
            };
            check(&device, single_kv_head, &[(3, 20)], 17)
        }

        #[test]
        fn long_context_matches_reference() -> Result<()> {
            let device = Device::new_metal(0)?;
            let long = Geometry {
                heads: 6,
                kv_heads: 2,
                ..model(DType::BF16, None)
            };
            check(&device, long, &[(37, 8211), (37, 0)], 12)?;
            let sliding = Geometry {
                window: Some(1024),
                ..long
            };
            check(&device, sliding, &[(37, 8211)], 13)
        }

        #[test]
        fn uncovered_shapes_are_declined() -> Result<()> {
            let device = Device::new_metal(0)?;
            let sequence = PagedPrefillSequence {
                first_token: 0,
                queries: 1,
                context: 0,
                table_row: 0,
            };
            let plan = PagedPrefillPlan::new(&[sequence], 1, &device)?;
            let supported = |heads, head_dim, cache_dtype, layout| -> Result<bool> {
                let cache = Tensor::zeros((1, 4, 32, head_dim), cache_dtype, &device)?;
                let attention = PagedPrefillAttention {
                    query: &Tensor::zeros((1, heads, head_dim), DType::F16, &device)?,
                    key_cache: &cache,
                    value_cache: &cache,
                    layout,
                    block_tables: &Tensor::zeros((1, 1), DType::U32, &device)?,
                    plan: &plan,
                    rel: None,
                    sinks: None,
                    scale: 1.0,
                    window: None,
                };
                Ok(attention.supported())
            };
            assert!(PagedPrefillPlan::available(&device));
            assert!(supported(4, 128, DType::F16, PagedKvLayout::Hnd)?);
            assert!(!supported(4, 256, DType::F16, PagedKvLayout::Hnd)?);
            assert!(!supported(6, 128, DType::F16, PagedKvLayout::Hnd)?);
            // the plan was built for one query head per kv head
            assert!(!supported(8, 128, DType::F16, PagedKvLayout::Hnd)?);
            assert!(!supported(4, 128, DType::BF16, PagedKvLayout::Hnd)?);
            assert!(!supported(4, 128, DType::F16, PagedKvLayout::Standard)?);
            Ok(())
        }
    }
}
