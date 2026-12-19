use candle_core::{
    cuda::cudarc::driver::{CudaSlice, CudaStream, SyncOnDrop},
    CudaDevice, CudaStorage, DType, Result, Shape, Storage, Tensor,
};
use half::bf16;

use super::ffi;
use crate::utils::slice_ptr_on_stream;

/// One layer's Huffman-coded weights on the GPU (an uploaded `amafloat_core::hgemv::HgemvLayout`).
#[derive(Debug)]
pub(crate) struct CudaWeights {
    stream: CudaSlice<u32>,
    slice_off: CudaSlice<u32>,
    lo: CudaSlice<u8>,
    lut: CudaSlice<u16>,
    pub(crate) n: usize,
    pub(crate) k: usize,
    slices: usize,
    grid: i32,
}

/// Device pointers of [`CudaWeights`], valid while the guards live.
struct WeightPtrs<'a> {
    stream: *const u32,
    slice_off: *const u32,
    lo: *const u8,
    lut: *const u16,
    _guards: [SyncOnDrop<'a>; 4],
}

impl CudaWeights {
    pub(crate) fn upload(
        dev: &CudaDevice,
        layout: &amafloat_core::hgemv::HgemvLayout,
        grid: i32,
    ) -> Result<Self> {
        Ok(Self {
            stream: dev.clone_htod(&layout.stream)?,
            slice_off: dev.clone_htod(&layout.slice_off)?,
            lo: dev.clone_htod(&layout.lo)?,
            lut: dev.clone_htod(&layout.lut)?,
            n: layout.n,
            k: layout.k,
            slices: layout.slices,
            grid,
        })
    }

    /// Bytes held on the device, without the read-ahead padding at the end of the stream.
    pub(crate) fn bytes(&self) -> usize {
        self.stream
            .len()
            .saturating_sub(amafloat_core::hgemv::STREAM_PAD)
            * std::mem::size_of::<u32>()
            + self.slice_off.len() * std::mem::size_of::<u32>()
            + self.lo.len()
            + self.lut.len() * std::mem::size_of::<u16>()
    }

    fn ptrs<'a>(&'a self, cuda_stream: &'a CudaStream) -> WeightPtrs<'a> {
        let (stream, g0) = slice_ptr_on_stream(&self.stream, 0, cuda_stream);
        let (slice_off, g1) = slice_ptr_on_stream(&self.slice_off, 0, cuda_stream);
        let (lo, g2) = slice_ptr_on_stream(&self.lo, 0, cuda_stream);
        let (lut, g3) = slice_ptr_on_stream(&self.lut, 0, cuda_stream);
        WeightPtrs {
            stream: stream as *const u32,
            slice_off: slice_off as *const u32,
            lo: lo as *const u8,
            lut: lut as *const u16,
            _guards: [g0, g1, g2, g3],
        }
    }
}

pub(crate) fn prepare_hgemv(dev: &CudaDevice, k: usize) -> Result<Option<i32>> {
    let k_i32 = i32::try_from(k).map_err(|_| candle_core::Error::Msg("K exceeds i32".into()))?;
    dev.cuda_stream()
        .context()
        .bind_to_thread()
        .map_err(candle_core::Error::wrap)?;
    let mut grid = 0i32;
    let mut max_smem = 0i32;
    let rc = unsafe { ffi::amafloat_prepare_hgemv(k_i32, &mut grid, &mut max_smem) };
    if rc == 0 && grid > 0 {
        Ok(Some(grid))
    } else {
        Ok(None)
    }
}

pub(crate) fn hgemv(
    dev: &CudaDevice,
    w: &CudaWeights,
    x: &Tensor,
    bias: Option<&Tensor>,
) -> Result<Tensor> {
    let (n, k) = (w.n, w.k);
    if x.dtype() != DType::BF16 {
        candle_core::bail!("AmaFloat hgemv expected BF16 input, got {:?}", x.dtype());
    }
    let x = if x.is_contiguous() {
        x.clone()
    } else {
        x.contiguous()?
    };
    let cuda_stream = dev.cuda_stream();

    let (x_storage, x_layout) = x.storage_and_layout();
    let x_slice = match &*x_storage {
        Storage::Cuda(cs) => cs.as_cuda_slice::<bf16>()?,
        _ => candle_core::bail!("AmaFloat hgemv expected CUDA storage for input"),
    };
    let (x_ptr, _x_guard) = slice_ptr_on_stream(x_slice, x_layout.start_offset(), &cuda_stream);

    let bias_locked = bias.map(|b| b.storage_and_layout());
    let (bias_ptr, _bias_guard) = if let Some((b_storage, b_layout)) = &bias_locked {
        let b_slice = match &**b_storage {
            Storage::Cuda(cs) => cs.as_cuda_slice::<bf16>()?,
            _ => candle_core::bail!("AmaFloat hgemv expected CUDA storage for bias"),
        };
        let (ptr, guard) = slice_ptr_on_stream(b_slice, b_layout.start_offset(), &cuda_stream);
        (ptr as *const u16, Some(guard))
    } else {
        (std::ptr::null(), None)
    };

    let wp = w.ptrs(&cuda_stream);

    let output = dev.alloc_zeros::<bf16>(n)?;
    let (out_ptr, out_guard) = slice_ptr_on_stream(&output, 0, &cuda_stream);

    let rc = unsafe {
        ffi::launch_amafloat_hgemv(
            wp.stream,
            wp.slice_off,
            wp.lo,
            wp.lut,
            x_ptr as *const u16,
            bias_ptr,
            out_ptr as *mut u16,
            n as i32,
            k as i32,
            w.slices as i32,
            w.grid,
            cuda_stream.cu_stream(),
        )
    };
    if rc != 0 {
        candle_core::bail!("AmaFloat hgemv CUDA kernel launch failed with cudaError_t={rc}");
    }

    drop(out_guard);
    let output_storage = CudaStorage::wrap_cuda_slice(output, dev.clone());
    Ok(Tensor::from((
        Storage::Cuda(output_storage),
        Shape::from((1, n)),
    )))
}

pub(crate) fn dequant_bf16(dev: &CudaDevice, w: &CudaWeights) -> Result<Tensor> {
    let (n, k) = (w.n, w.k);
    let cuda_stream = dev.cuda_stream();

    let wp = w.ptrs(&cuda_stream);

    let output = dev.alloc_zeros::<bf16>(n * k)?;
    let (out_ptr, out_guard) = slice_ptr_on_stream(&output, 0, &cuda_stream);

    let rc = unsafe {
        ffi::launch_amafloat_dequant_bf16(
            wp.stream,
            wp.slice_off,
            wp.lo,
            wp.lut,
            out_ptr as *mut u16,
            n as i32,
            k as i32,
            w.slices as i32,
            cuda_stream.cu_stream(),
        )
    };
    if rc != 0 {
        candle_core::bail!("AmaFloat dequant_bf16 CUDA kernel launch failed with cudaError_t={rc}");
    }

    drop(out_guard);
    let output_storage = CudaStorage::wrap_cuda_slice(output, dev.clone());
    Ok(Tensor::from((
        Storage::Cuda(output_storage),
        Shape::from((n, k)),
    )))
}

pub(crate) fn gather_rows(
    dev: &CudaDevice,
    w: &CudaWeights,
    ids: &Tensor,
    scale: Option<f32>,
) -> Result<Tensor> {
    let (n, k) = (w.n, w.k);
    let num_ids = ids.elem_count();
    if num_ids == 0 {
        return Tensor::zeros((0, k), DType::BF16, &candle_core::Device::Cuda(dev.clone()));
    }
    let ids_u32 = ids.flatten_all()?.to_dtype(DType::U32)?.contiguous()?;
    let cuda_stream = dev.cuda_stream();

    let (ids_storage, ids_layout) = ids_u32.storage_and_layout();
    let ids_slice = match &*ids_storage {
        Storage::Cuda(cs) => cs.as_cuda_slice::<u32>()?,
        _ => candle_core::bail!("AmaFloat gather_rows expected CUDA storage for ids"),
    };
    let (ids_ptr, _ids_guard) =
        slice_ptr_on_stream(ids_slice, ids_layout.start_offset(), &cuda_stream);

    let wp = w.ptrs(&cuda_stream);

    let output = dev.alloc_zeros::<bf16>(num_ids * k)?;
    let (out_ptr, out_guard) = slice_ptr_on_stream(&output, 0, &cuda_stream);

    let rc = unsafe {
        ffi::launch_amafloat_gather_rows(
            wp.stream,
            wp.slice_off,
            wp.lo,
            wp.lut,
            ids_ptr as *const u32,
            out_ptr as *mut u16,
            num_ids as i32,
            n as i32,
            k as i32,
            w.slices as i32,
            scale.unwrap_or(1.0),
            scale.is_some(),
            cuda_stream.cu_stream(),
        )
    };
    if rc != 0 {
        candle_core::bail!("AmaFloat gather_rows CUDA kernel launch failed with cudaError_t={rc}");
    }

    drop(out_guard);
    let output_storage = CudaStorage::wrap_cuda_slice(output, dev.clone());
    Ok(Tensor::from((
        Storage::Cuda(output_storage),
        Shape::from((num_ids, k)),
    )))
}
