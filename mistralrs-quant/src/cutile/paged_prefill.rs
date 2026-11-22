//! Paged prefill attention on tensor cores after vLLM's Triton `kernel_unified_attention`: every query
//! block reads its keys and values in place through the block table and runs an online softmax.
#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]

use candle_core::{
    cuda::cudarc::driver::{DeviceRepr, SyncOnDrop},
    CudaDevice, CudaStorage, DType, Device, Result, Storage, Tensor,
};
use cutile::{
    cuda_async::{device_buffer::DevicePointer, device_operation::DeviceOp},
    tile_kernel::TileKernel,
};
use half::{bf16, f16};

use super::warmup::{CutileKernel, WarmupProgress};
use super::{catch_cutile_panic, context, jit_available};
use crate::relative_attention::{
    PagedKvLayout, PagedPrefillAttention, PagedPrefillPlan, PagedPrefillSequence,
    PAGED_PREFILL_BLOCK_ROWS,
};
use crate::utils::{slice_ptr_mut_on_stream, slice_ptr_on_stream};

// Keys per tile; 128 with 64 rows was the fastest of 16..256 on GB10 at 24 heads over 8 kv heads of 128 dims.
const KV_TILE: usize = 128;
const MAX_INDEXED_ELEMENTS: usize = i32::MAX as usize;
const MAX_EXACT_FLOAT_INTEGER: usize = 1 << 24;

#[cutile::module]
mod kernels {
    use cutile::core::*;

    // Grid (query blocks, kv heads). A plan row is [first token, queries, first position, sequence]; the M
    // rows of a block are its queries times the G query heads sharing the kv head, padded to a power of
    // two. Caches are [blocks, kv heads, D / X, BS, X] with X = KX for keys and VX for values.
    #[cutile::entry(unchecked_accesses = false)]
    pub unsafe fn paged_prefill_attention<
        T: ElementType,
        const G: i32,
        const M: i32,
        const D: i32,
        const BN: i32,
        const BS: i32,
        const KX: i32,
        const VX: i32,
        const WINDOW: i32,
        const EXTENT: i32,
        const SINKS: i32,
    >(
        out_ptr: *mut T,
        q_ptr: *mut T,
        k_ptr: *mut T,
        v_ptr: *mut T,
        tables_ptr: *mut i32,
        plan_ptr: *mut i32,
        rel_ptr: *mut f32,
        sinks_ptr: *mut f32,
        table_stride_f: f32,
        n_q_heads: i32,
        n_kv_heads: i32,
        scale_log2: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let block: i32 = pid.0;
        let kv_head: i32 = pid.1;
        // Exact f32 integers keep the table width out of the divisibility specializations.
        let ts_t: Tile<f32, { [1] }> = broadcast_scalar(table_stride_f, const_shape![1]);
        let ts_i: Tile<i32, { [1] }> = convert_tile(ts_t);
        let ts_s: Tile<i32, { [] }> = ts_i.reshape(const_shape![]);
        let table_stride: i32 = tile_to_scalar(ts_s);

        let pl_p0: PointerTile<*mut i32, { [] }> = pointer_to_tile(plan_ptr);
        let pl_p1: PointerTile<*mut i32, { [1] }> = pl_p0.reshape(const_shape![1]);
        let pl_o0: Tile<i32, { [1] }> = broadcast_scalar(block * 4, const_shape![1]);
        let pl_q0: PointerTile<*mut i32, { [1] }> = pl_p1.offset_tile(pl_o0);
        let (pl_t0, _): (Tile<i32, { [1] }>, Token) = load_ptr_tko(
            pl_q0,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            None,
            Latency::<0>,
        );
        let pl_o1: Tile<i32, { [1] }> = broadcast_scalar(block * 4 + 1, const_shape![1]);
        let pl_q1: PointerTile<*mut i32, { [1] }> = pl_p1.offset_tile(pl_o1);
        let (pl_t1, _): (Tile<i32, { [1] }>, Token) = load_ptr_tko(
            pl_q1,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            None,
            Latency::<0>,
        );
        let pl_o2: Tile<i32, { [1] }> = broadcast_scalar(block * 4 + 2, const_shape![1]);
        let pl_q2: PointerTile<*mut i32, { [1] }> = pl_p1.offset_tile(pl_o2);
        let (pl_t2, _): (Tile<i32, { [1] }>, Token) = load_ptr_tko(
            pl_q2,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            None,
            Latency::<0>,
        );
        let pl_o3: Tile<i32, { [1] }> = broadcast_scalar(block * 4 + 3, const_shape![1]);
        let pl_q3: PointerTile<*mut i32, { [1] }> = pl_p1.offset_tile(pl_o3);
        let (pl_t3, _): (Tile<i32, { [1] }>, Token) = load_ptr_tko(
            pl_q3,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            None,
            Latency::<0>,
        );
        let pl_s0: Tile<i32, { [] }> = pl_t0.reshape(const_shape![]);
        let first_token: i32 = tile_to_scalar(pl_s0);
        let pl_s1: Tile<i32, { [] }> = pl_t1.reshape(const_shape![]);
        let n_q: i32 = tile_to_scalar(pl_s1);
        let pl_s2: Tile<i32, { [] }> = pl_t2.reshape(const_shape![]);
        let pos0: i32 = tile_to_scalar(pl_s2);
        let pl_s3: Tile<i32, { [] }> = pl_t3.reshape(const_shape![]);
        let seq: i32 = tile_to_scalar(pl_s3);

        let last_pos: i32 = pos0 + n_q - 1;
        let mut first_key: i32 = 0;
        if WINDOW > 0 {
            first_key = max(0i32, pos0 - WINDOW + 1);
        }
        let tile_lo: i32 = first_key / BN;
        let tile_hi: i32 = last_pos / BN + 1;

        let iota_m: Tile<i32, { [M] }> = iota(const_shape![M]);
        let iota_d: Tile<i32, { [D] }> = iota(const_shape![D]);
        let iota_n: Tile<i32, { [BN] }> = iota(const_shape![BN]);
        let g_m: Tile<i32, { [M] }> = broadcast_scalar(G, const_shape![M]);
        let qi: Tile<i32, { [M] }> = iota_m / g_m;
        let gi: Tile<i32, { [M] }> = iota_m - qi * g_m;
        let nq_m: Tile<i32, { [M] }> = broadcast_scalar(n_q, const_shape![M]);
        let row_ok: Tile<bool, { [M] }> = lt_tile(qi, nq_m);
        let zero_m_i: Tile<i32, { [M] }> = constant(0i32, const_shape![M]);
        let qi_ok: Tile<i32, { [M] }> = select(row_ok, qi, zero_m_i);
        let token_m: Tile<i32, { [M] }> = broadcast_scalar(first_token, const_shape![M]) + qi_ok;
        let heads_m: Tile<i32, { [M] }> = broadcast_scalar(n_q_heads, const_shape![M]);
        let head0_m: Tile<i32, { [M] }> = broadcast_scalar(kv_head * G, const_shape![M]);
        let hrow: Tile<i32, { [M] }> = token_m * heads_m + head0_m + gi;
        let qpos: Tile<i32, { [M] }> = broadcast_scalar(pos0, const_shape![M]) + qi;
        let dim_m: Tile<i32, { [M] }> = broadcast_scalar(D, const_shape![M]);
        let q_off: Tile<i32, { [M, D] }> = (hrow * dim_m)
            .reshape(const_shape![M, 1])
            .broadcast(const_shape![M, D])
            + iota_d
                .reshape(const_shape![1, D])
                .broadcast(const_shape![M, D]);
        let row_md: Tile<bool, { [M, D] }> = row_ok
            .reshape(const_shape![M, 1])
            .broadcast(const_shape![M, D]);
        let q_p0: PointerTile<*mut T, { [] }> = pointer_to_tile(q_ptr);
        let q_p1: PointerTile<*mut T, { [1, 1] }> = q_p0.reshape(const_shape![1, 1]);
        let q_p2: PointerTile<*mut T, { [M, D] }> = q_p1.broadcast(const_shape![M, D]);
        let q_ptrs: PointerTile<*mut T, { [M, D] }> = q_p2.offset_tile(q_off);
        let (q_raw, _): (Tile<T, { [M, D] }>, Token) = load_ptr_tko(
            q_ptrs,
            ordering::Weak,
            None::<scope::TileBlock>,
            Some(row_md),
            None,
            None,
            Latency::<0>,
        );
        let zero_md_t: Tile<T, { [M, D] }> = constant(T::ZERO, const_shape![M, D]);
        let q_tile: Tile<T, { [M, D] }> = select(row_md, q_raw, zero_md_t);

        let neg_inf_m: Tile<f32, { [M] }> = constant(f32::NEG_INFINITY, const_shape![M]);
        let zero_m: Tile<f32, { [M] }> = constant(0.0f32, const_shape![M]);
        let mut m: Tile<f32, { [M] }> = neg_inf_m;
        let mut l: Tile<f32, { [M] }> = zero_m;
        if SINKS == 1i32 {
            let s_p0: PointerTile<*mut f32, { [] }> = pointer_to_tile(sinks_ptr);
            let s_p1: PointerTile<*mut f32, { [1] }> = s_p0.reshape(const_shape![1]);
            let s_p2: PointerTile<*mut f32, { [M] }> = s_p1.broadcast(const_shape![M]);
            let s_ptrs: PointerTile<*mut f32, { [M] }> = s_p2.offset_tile(hrow);
            let (sink_raw, _): (Tile<f32, { [M] }>, Token) = load_ptr_tko(
                s_ptrs,
                ordering::Weak,
                None::<scope::TileBlock>,
                Some(row_ok),
                None,
                None,
                Latency::<0>,
            );
            let log2e_m: Tile<f32, { [M] }> = constant(1.442_695f32, const_shape![M]);
            let sink_log2: Tile<f32, { [M] }> = sink_raw * log2e_m;
            m = select(row_ok, sink_log2, neg_inf_m);
            l = constant(1.0f32, const_shape![M]);
        }
        let mut acc: Tile<f32, { [M, D] }> = constant(0.0f32, const_shape![M, D]);

        let kx_d: Tile<i32, { [D] }> = broadcast_scalar(KX, const_shape![D]);
        let k_chunk: Tile<i32, { [D] }> = iota_d / kx_d;
        let k_doff: Tile<i32, { [D] }> =
            k_chunk * broadcast_scalar(BS * KX, const_shape![D]) + iota_d - k_chunk * kx_d;
        let vx_d: Tile<i32, { [D] }> = broadcast_scalar(VX, const_shape![D]);
        let v_chunk: Tile<i32, { [D] }> = iota_d / vx_d;
        let v_doff: Tile<i32, { [D] }> =
            v_chunk * broadcast_scalar(BS * VX, const_shape![D]) + iota_d - v_chunk * vx_d;
        let k_doff_dn: Tile<i32, { [D, BN] }> = k_doff
            .reshape(const_shape![D, 1])
            .broadcast(const_shape![D, BN]);
        let v_doff_nd: Tile<i32, { [BN, D] }> = v_doff
            .reshape(const_shape![1, D])
            .broadcast(const_shape![BN, D]);
        let first_n: Tile<i32, { [BN] }> = broadcast_scalar(first_key, const_shape![BN]);
        let last_n: Tile<i32, { [BN] }> = broadcast_scalar(last_pos, const_shape![BN]);
        let bs_n: Tile<i32, { [BN] }> = broadcast_scalar(BS, const_shape![BN]);
        let kvh_n: Tile<i32, { [BN] }> = broadcast_scalar(n_kv_heads, const_shape![BN]);
        let head_n: Tile<i32, { [BN] }> = broadcast_scalar(kv_head, const_shape![BN]);
        let span_n: Tile<i32, { [BN] }> = broadcast_scalar(D * BS, const_shape![BN]);
        let kx_n: Tile<i32, { [BN] }> = broadcast_scalar(KX, const_shape![BN]);
        let vx_n: Tile<i32, { [BN] }> = broadcast_scalar(VX, const_shape![BN]);
        let table_n: Tile<i32, { [BN] }> = broadcast_scalar(seq * table_stride, const_shape![BN]);
        let tb_p0: PointerTile<*mut i32, { [] }> = pointer_to_tile(tables_ptr);
        let tb_p1: PointerTile<*mut i32, { [1] }> = tb_p0.reshape(const_shape![1]);
        let tb_p2: PointerTile<*mut i32, { [BN] }> = tb_p1.broadcast(const_shape![BN]);
        let k_p0: PointerTile<*mut T, { [] }> = pointer_to_tile(k_ptr);
        let k_p1: PointerTile<*mut T, { [1, 1] }> = k_p0.reshape(const_shape![1, 1]);
        let k_p2: PointerTile<*mut T, { [D, BN] }> = k_p1.broadcast(const_shape![D, BN]);
        let v_p0: PointerTile<*mut T, { [] }> = pointer_to_tile(v_ptr);
        let v_p1: PointerTile<*mut T, { [1, 1] }> = v_p0.reshape(const_shape![1, 1]);
        let v_p2: PointerTile<*mut T, { [BN, D] }> = v_p1.broadcast(const_shape![BN, D]);
        let r_p0: PointerTile<*mut f32, { [] }> = pointer_to_tile(rel_ptr);
        let r_p1: PointerTile<*mut f32, { [1, 1] }> = r_p0.reshape(const_shape![1, 1]);
        let r_p2: PointerTile<*mut f32, { [M, BN] }> = r_p1.broadcast(const_shape![M, BN]);
        let zero_dn_t: Tile<T, { [D, BN] }> = constant(T::ZERO, const_shape![D, BN]);
        let zero_nd_t: Tile<T, { [BN, D] }> = constant(T::ZERO, const_shape![BN, D]);
        let zero_mn: Tile<f32, { [M, BN] }> = constant(0.0f32, const_shape![M, BN]);
        let zero_mn_i: Tile<i32, { [M, BN] }> = constant(0i32, const_shape![M, BN]);
        let neg_inf_mn: Tile<f32, { [M, BN] }> = constant(f32::NEG_INFINITY, const_shape![M, BN]);
        let scale_mn: Tile<f32, { [M, BN] }> = broadcast_scalar(scale_log2, const_shape![M, BN]);
        let log2e_mn: Tile<f32, { [M, BN] }> = constant(1.442_695f32, const_shape![M, BN]);
        let qpos_mn: Tile<i32, { [M, BN] }> = qpos
            .reshape(const_shape![M, 1])
            .broadcast(const_shape![M, BN]);
        let row_mn: Tile<bool, { [M, BN] }> = row_ok
            .reshape(const_shape![M, 1])
            .broadcast(const_shape![M, BN]);
        let window_mn: Tile<i32, { [M, BN] }> = broadcast_scalar(WINDOW, const_shape![M, BN]);
        let extent_mn: Tile<i32, { [M, BN] }> = broadcast_scalar(EXTENT, const_shape![M, BN]);
        let rel_row_mn: Tile<i32, { [M, BN] }> = (hrow * broadcast_scalar(EXTENT, const_shape![M]))
            .reshape(const_shape![M, 1])
            .broadcast(const_shape![M, BN]);

        for j in tile_lo..tile_hi {
            let kpos: Tile<i32, { [BN] }> = broadcast_scalar(j * BN, const_shape![BN]) + iota_n;
            let k_ok: Tile<bool, { [BN] }> = ge_tile(kpos, first_n) & le_tile(kpos, last_n);
            // masked lanes resolve to the last query's own slot, which is always mapped
            let kp: Tile<i32, { [BN] }> = select(k_ok, kpos, last_n);
            let page: Tile<i32, { [BN] }> = kp / bs_n;
            let tb_off: Tile<i32, { [BN] }> = table_n + page;
            let tb_ptrs: PointerTile<*mut i32, { [BN] }> = tb_p2.offset_tile(tb_off);
            let (blk, _): (Tile<i32, { [BN] }>, Token) = load_ptr_tko(
                tb_ptrs,
                ordering::Weak,
                None::<scope::TileBlock>,
                None,
                None,
                None,
                Latency::<0>,
            );
            let slot: Tile<i32, { [BN] }> = kp - page * bs_n;
            let head_base: Tile<i32, { [BN] }> = (blk * kvh_n + head_n) * span_n;
            let k_base: Tile<i32, { [BN] }> = head_base + slot * kx_n;
            let v_base: Tile<i32, { [BN] }> = head_base + slot * vx_n;
            let k_off: Tile<i32, { [D, BN] }> = k_doff_dn
                + k_base
                    .reshape(const_shape![1, BN])
                    .broadcast(const_shape![D, BN]);
            let v_off: Tile<i32, { [BN, D] }> = v_doff_nd
                + v_base
                    .reshape(const_shape![BN, 1])
                    .broadcast(const_shape![BN, D]);
            let k_mask: Tile<bool, { [D, BN] }> = k_ok
                .reshape(const_shape![1, BN])
                .broadcast(const_shape![D, BN]);
            let v_mask: Tile<bool, { [BN, D] }> = k_ok
                .reshape(const_shape![BN, 1])
                .broadcast(const_shape![BN, D]);
            let k_ptrs: PointerTile<*mut T, { [D, BN] }> = k_p2.offset_tile(k_off);
            let v_ptrs: PointerTile<*mut T, { [BN, D] }> = v_p2.offset_tile(v_off);
            let (k_raw, _): (Tile<T, { [D, BN] }>, Token) = load_ptr_tko(
                k_ptrs,
                ordering::Weak,
                None::<scope::TileBlock>,
                Some(k_mask),
                None,
                None,
                Latency::<0>,
            );
            let (v_raw, _): (Tile<T, { [BN, D] }>, Token) = load_ptr_tko(
                v_ptrs,
                ordering::Weak,
                None::<scope::TileBlock>,
                Some(v_mask),
                None,
                None,
                Latency::<0>,
            );
            let k_tile: Tile<T, { [D, BN] }> = select(k_mask, k_raw, zero_dn_t);
            let v_tile: Tile<T, { [BN, D] }> = select(v_mask, v_raw, zero_nd_t);

            let dots: Tile<f32, { [M, BN] }> = mmaf(q_tile, k_tile, zero_mn);
            let mut s: Tile<f32, { [M, BN] }> = dots * scale_mn;
            let dist: Tile<i32, { [M, BN] }> = qpos_mn
                - kpos
                    .reshape(const_shape![1, BN])
                    .broadcast(const_shape![M, BN]);
            let mut ok: Tile<bool, { [M, BN] }> = row_mn
                & k_ok
                    .reshape(const_shape![1, BN])
                    .broadcast(const_shape![M, BN])
                & ge_tile(dist, zero_mn_i);
            if WINDOW > 0 {
                ok = ok & lt_tile(dist, window_mn);
            }
            if EXTENT > 0 {
                // the bias table only reaches EXTENT keys back from the block's first query
                if pos0 - (j * BN + BN - 1) < EXTENT {
                    let b_ok: Tile<bool, { [M, BN] }> = ok & lt_tile(dist, extent_mn);
                    let b_dist: Tile<i32, { [M, BN] }> = select(b_ok, dist, zero_mn_i);
                    let b_off: Tile<i32, { [M, BN] }> = rel_row_mn + b_dist;
                    let b_ptrs: PointerTile<*mut f32, { [M, BN] }> = r_p2.offset_tile(b_off);
                    let (b_raw, _): (Tile<f32, { [M, BN] }>, Token) = load_ptr_tko(
                        b_ptrs,
                        ordering::Weak,
                        None::<scope::TileBlock>,
                        Some(b_ok),
                        None,
                        None,
                        Latency::<0>,
                    );
                    let bias: Tile<f32, { [M, BN] }> = select(b_ok, b_raw, zero_mn);
                    s = s + bias * log2e_mn;
                }
            }
            s = select(ok, s, neg_inf_mn);

            let tile_max_raw: Tile<f32, { [M] }> = reduce_max(s, 1i32);
            let tile_max: Tile<f32, { [M] }> = tile_max_raw.reshape(const_shape![M]);
            let m_new: Tile<f32, { [M] }> = max_tile(m, tile_max);
            // a row with nothing attended yet keeps its -inf maximum without inf - inf below
            let attended: Tile<bool, { [M] }> = gt_tile(m_new, neg_inf_m);
            let shift: Tile<f32, { [M] }> = select(attended, m_new, zero_m);
            let shifted: Tile<f32, { [M, BN] }> = s - shift
                .reshape(const_shape![M, 1])
                .broadcast(const_shape![M, BN]);
            let p: Tile<f32, { [M, BN] }> = exp2(shifted, ftz::Disabled);
            let decay: Tile<f32, { [M] }> = m - shift;
            let alpha: Tile<f32, { [M] }> = exp2(decay, ftz::Disabled);
            let p_sum_raw: Tile<f32, { [M] }> = reduce_sum(p, 1i32);
            let p_sum: Tile<f32, { [M] }> = p_sum_raw.reshape(const_shape![M]);
            l = l * alpha + p_sum;
            let p_t: Tile<T, { [M, BN] }> = convert_tile(p);
            let acc_scaled: Tile<f32, { [M, D] }> = acc
                * alpha
                    .reshape(const_shape![M, 1])
                    .broadcast(const_shape![M, D]);
            acc = mmaf(p_t, v_tile, acc_scaled);
            m = m_new;
        }

        let out: Tile<f32, { [M, D] }> =
            acc / l.reshape(const_shape![M, 1]).broadcast(const_shape![M, D]);
        let out_t: Tile<T, { [M, D] }> = convert_tile(out);
        let o_p0: PointerTile<*mut T, { [] }> = pointer_to_tile(out_ptr);
        let o_p1: PointerTile<*mut T, { [1, 1] }> = o_p0.reshape(const_shape![1, 1]);
        let o_p2: PointerTile<*mut T, { [M, D] }> = o_p1.broadcast(const_shape![M, D]);
        let o_ptrs: PointerTile<*mut T, { [M, D] }> = o_p2.offset_tile(q_off);
        store_ptr_tko(
            o_ptrs,
            out_t,
            ordering::Weak,
            None::<scope::TileBlock>,
            Some(row_md),
            None,
            Latency::<0>,
        );
    }
}

fn device_addr<'a>(
    storage: &'a CudaStorage,
    dtype: DType,
    offset: usize,
    stream: &'a candle_core::cuda::cudarc::driver::CudaStream,
) -> Result<(u64, SyncOnDrop<'a>)> {
    Ok(match dtype {
        DType::BF16 => slice_ptr_on_stream(storage.as_cuda_slice::<bf16>()?, offset, stream),
        DType::F16 => slice_ptr_on_stream(storage.as_cuda_slice::<f16>()?, offset, stream),
        DType::F32 => slice_ptr_on_stream(storage.as_cuda_slice::<f32>()?, offset, stream),
        DType::I32 => slice_ptr_on_stream(storage.as_cuda_slice::<i32>()?, offset, stream),
        DType::U32 => slice_ptr_on_stream(storage.as_cuda_slice::<u32>()?, offset, stream),
        other => candle_core::bail!("cuTile paged prefill does not take {other:?} operands"),
    })
}

// Keeps the storage borrow alive for as long as the address is used
macro_rules! cuda_addr {
    ($tensor:expr, $stream:expr, $held:ident, $addr:ident, $guard:ident) => {
        let $held = $tensor.storage_and_layout();
        let Storage::Cuda(storage) = &*$held.0 else {
            candle_core::bail!("cuTile paged prefill operands must be CUDA tensors")
        };
        let ($addr, $guard) =
            device_addr(storage, $tensor.dtype(), $held.1.start_offset(), $stream)?;
    };
}

/// Cache geometry and attention features one compiled kernel variant covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagedPrefillShape {
    pub dtype: DType,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub block_size: usize,
    pub layout: PagedKvLayout,
    pub window: Option<usize>,
    /// Backward distances the bias table covers; 0 without a bias.
    pub extent: usize,
    pub sinks: bool,
}

impl PagedPrefillShape {
    fn of(args: &PagedPrefillAttention<'_>) -> Result<Self> {
        let (_, heads, head_dim) = args.query.dims3()?;
        let (_, kv_heads, value_rows, value_cols) = args.value_cache.dims4()?;
        let block_size = match args.layout {
            PagedKvLayout::Standard => value_cols,
            PagedKvLayout::Hnd => value_rows,
        };
        Ok(Self {
            dtype: args.query.dtype(),
            heads,
            kv_heads,
            head_dim,
            block_size,
            layout: args.layout,
            window: args.window,
            extent: args
                .rel
                .map_or(Ok(0), |rel| rel.dim(candle_core::D::Minus1))?,
            sinks: args.sinks.is_some(),
        })
    }

    fn group(&self) -> usize {
        self.heads / self.kv_heads.max(1)
    }

    fn covered(&self) -> bool {
        matches!(self.dtype, DType::BF16 | DType::F16)
            && self.kv_heads > 0
            && self.heads == self.group() * self.kv_heads
            && self.group() <= PAGED_PREFILL_BLOCK_ROWS
            && self.head_dim.is_power_of_two()
            && self.block_size.is_power_of_two()
            && self.head_dim.is_multiple_of(self.key_chunk())
    }

    fn key_chunk(&self) -> usize {
        match self.layout {
            PagedKvLayout::Standard => PagedKvLayout::standard_key_chunk(self.dtype),
            PagedKvLayout::Hnd => self.head_dim,
        }
    }

    fn cache_dims(&self, blocks: usize) -> (Vec<usize>, Vec<usize>) {
        let x = self.key_chunk();
        match self.layout {
            PagedKvLayout::Standard => (
                vec![blocks, self.kv_heads, self.head_dim / x, self.block_size, x],
                vec![blocks, self.kv_heads, self.head_dim, self.block_size],
            ),
            PagedKvLayout::Hnd => {
                let dims = vec![blocks, self.kv_heads, self.block_size, self.head_dim];
                (dims.clone(), dims)
            }
        }
    }

    fn generics(&self) -> Vec<String> {
        let group = self.group();
        let dtype = if self.dtype == DType::F16 {
            "f16"
        } else {
            "bf16"
        };
        let value_chunk = match self.layout {
            PagedKvLayout::Standard => 1,
            PagedKvLayout::Hnd => self.head_dim,
        };
        let mut generics = vec![dtype.to_owned()];
        generics.extend(
            [
                group,
                PAGED_PREFILL_BLOCK_ROWS,
                self.head_dim,
                KV_TILE,
                self.block_size,
                self.key_chunk(),
                value_chunk,
                self.window.unwrap_or(0),
                self.extent,
                usize::from(self.sinks),
            ]
            .map(|value| value.to_string()),
        );
        generics
    }
}

/// Whether the kernel covers these tensors on this device.
pub fn paged_prefill_supported(args: &PagedPrefillAttention<'_>, dev: &CudaDevice) -> bool {
    let Ok(shape) = PagedPrefillShape::of(args) else {
        return false;
    };
    let indexed = |tensor: &Tensor| tensor.elem_count() <= MAX_INDEXED_ELEMENTS;
    let on_device = |tensor: &Tensor| tensor.device().same_device(args.query.device());
    let (key_dims, value_dims) = shape.cache_dims(args.value_cache.dims()[0]);
    shape.covered()
        && args.plan.block_queries() == PagedPrefillPlan::block_queries_for(shape.group())
        && jit_available(dev)
        && args.key_cache.dims() == key_dims
        && args.value_cache.dims() == value_dims
        && args.key_cache.dtype() == shape.dtype
        && args.value_cache.dtype() == shape.dtype
        && matches!(args.block_tables.dtype(), DType::U32 | DType::I32)
        && args
            .block_tables
            .dim(1)
            .is_ok_and(|w| w <= MAX_EXACT_FLOAT_INTEGER)
        && args
            .rel
            .is_none_or(|rel| rel.dtype() == DType::F32 && indexed(rel))
        && args.sinks.is_none_or(|sinks| sinks.dtype() == DType::F32)
        && [args.query, args.key_cache, args.value_cache]
            .into_iter()
            .all(|tensor| indexed(tensor) && on_device(tensor))
        && on_device(args.block_tables)
        && on_device(args.plan.blocks())
}

/// Attention output `[tokens, heads, head_dim]` in the query dtype; rows of padding tokens are unset.
pub fn cutile_paged_prefill(args: &PagedPrefillAttention<'_>, dev: &CudaDevice) -> Result<Tensor> {
    let shape = PagedPrefillShape::of(args)?;
    match shape.dtype {
        DType::BF16 => launch::<bf16>(args, &shape, dev, false),
        DType::F16 => launch::<f16>(args, &shape, dev, false),
        dtype => candle_core::bail!("cuTile paged prefill does not take {dtype:?} queries"),
    }
}

fn launch<T>(
    args: &PagedPrefillAttention<'_>,
    shape: &PagedPrefillShape,
    dev: &CudaDevice,
    compile_only: bool,
) -> Result<Tensor>
where
    T: DeviceRepr + candle_core::cuda_backend::CudaDType + cutile::DType + Send,
{
    let stream = dev.cuda_stream();
    let query = args.query.contiguous()?;
    let rel = args.rel.map(Tensor::contiguous).transpose()?;
    let sinks = args.sinks.map(Tensor::contiguous).transpose()?;
    let tables = args.block_tables.contiguous()?;
    let plan = args.plan.blocks();
    let blocks = plan.dim(0)?;
    // every row a plan block covers is written before it is read
    let mut out = unsafe { dev.alloc::<T>(query.elem_count())? };
    if blocks > 0 {
        cuda_addr!(query, &stream, q_held, q_addr, _q_guard);
        cuda_addr!(args.key_cache, &stream, k_held, k_addr, _k_guard);
        cuda_addr!(args.value_cache, &stream, v_held, v_addr, _v_guard);
        cuda_addr!(tables, &stream, tb_held, tb_addr, _tb_guard);
        cuda_addr!(plan, &stream, pl_held, pl_addr, _pl_guard);
        // unused operands alias the query: their loads are compiled out
        let rel = rel.as_ref().unwrap_or(&query);
        let sinks = sinks.as_ref().unwrap_or(&query);
        cuda_addr!(rel, &stream, rel_held, rel_addr, _rel_guard);
        cuda_addr!(sinks, &stream, sink_held, sink_addr, _sink_guard);
        let (out_addr, _out_guard) = slice_ptr_mut_on_stream(&mut out, 0, &stream);
        let kernel = unsafe {
            kernels::paged_prefill_attention(
                DevicePointer::<T>::from_cu_deviceptr(out_addr),
                DevicePointer::<T>::from_cu_deviceptr(q_addr),
                DevicePointer::<T>::from_cu_deviceptr(k_addr),
                DevicePointer::<T>::from_cu_deviceptr(v_addr),
                DevicePointer::<i32>::from_cu_deviceptr(tb_addr),
                DevicePointer::<i32>::from_cu_deviceptr(pl_addr),
                DevicePointer::<f32>::from_cu_deviceptr(rel_addr),
                DevicePointer::<f32>::from_cu_deviceptr(sink_addr),
                tables.dim(1)? as f32,
                shape.heads as i32,
                shape.kv_heads as i32,
                args.scale * std::f32::consts::LOG2_E,
            )
        }
        .generics(shape.generics())
        .grid((blocks as u32, shape.kv_heads as u32, 1));
        let cutile_stream = context::stream(dev);
        catch_cutile_panic("paged prefill attention", || unsafe {
            if compile_only {
                kernel.compile_on(&cutile_stream).map_err(|error| {
                    candle_core::Error::msg(format!("cuTile paged prefill compile: {error:?}"))
                })?;
            } else {
                kernel.async_on(&cutile_stream).map_err(|error| {
                    candle_core::Error::msg(format!("cuTile paged prefill launch: {error:?}"))
                })?;
            }
            Ok(())
        })?;
    }
    Ok(Tensor::from((
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
        query.shape().clone(),
    )))
}

static WARM_SHAPES: std::sync::Mutex<Vec<PagedPrefillShape>> = std::sync::Mutex::new(Vec::new());

/// Ask the startup warmup to compile the paged prefill kernel for `shape`.
pub fn register_paged_prefill_shape(shape: PagedPrefillShape) {
    let mut shapes = WARM_SHAPES.lock().unwrap();
    if !shapes.contains(&shape) {
        shapes.push(shape);
        super::warmup::mark_dirty();
    }
}

pub struct PagedPrefillKernel;

pub(super) static PAGED_PREFILL: PagedPrefillKernel = PagedPrefillKernel;

impl PagedPrefillKernel {
    fn compile(shape: &PagedPrefillShape, dev: &CudaDevice) -> Result<()> {
        let device = Device::Cuda(dev.clone());
        let (key_dims, value_dims) = shape.cache_dims(1);
        let plan = PagedPrefillPlan::new(
            &[PagedPrefillSequence {
                first_token: 0,
                queries: 1,
                context: 0,
                table_row: 0,
            }],
            shape.group(),
            &device,
        )?;
        let rel = Tensor::zeros((1, shape.heads, shape.extent.max(1)), DType::F32, &device)?;
        let sinks = Tensor::zeros((1, shape.heads), DType::F32, &device)?;
        let args = PagedPrefillAttention {
            query: &Tensor::zeros((1, shape.heads, shape.head_dim), shape.dtype, &device)?,
            key_cache: &Tensor::zeros(key_dims, shape.dtype, &device)?,
            value_cache: &Tensor::zeros(value_dims, shape.dtype, &device)?,
            layout: shape.layout,
            block_tables: &Tensor::zeros((1, 1), DType::U32, &device)?,
            plan: &plan,
            rel: (shape.extent > 0).then_some(&rel),
            sinks: shape.sinks.then_some(&sinks),
            scale: 1.0,
            window: shape.window,
        };
        match shape.dtype {
            DType::F16 => launch::<f16>(&args, shape, dev, true),
            _ => launch::<bf16>(&args, shape, dev, true),
        }
        .map(drop)
    }
}

impl CutileKernel for PagedPrefillKernel {
    fn warm(&self, dev: &CudaDevice, silent: bool) -> Result<()> {
        let shapes = WARM_SHAPES.lock().unwrap().clone();
        if shapes.is_empty() || !jit_available(dev) {
            return Ok(());
        }
        tracing::info!("Warming cuTile paged prefill attention kernels.");
        let progress = WarmupProgress::new("paged prefill attention", shapes.len(), silent);
        for shape in shapes.iter().filter(|shape| shape.covered()) {
            let stage = format!(
                "{:?} heads={}/{} window={:?}",
                shape.dtype, shape.heads, shape.kv_heads, shape.window
            );
            if let Err(err) = progress.run(stage, || Self::compile(shape, dev)) {
                tracing::warn!("cuTile paged prefill warmup failed: {err}");
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "paged_prefill_tests.rs"]
mod tests;
