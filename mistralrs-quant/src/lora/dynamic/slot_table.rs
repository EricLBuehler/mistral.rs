use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
};

use candle_core::{
    cuda::cudarc::driver::{CudaSlice, CudaStream},
    CudaDevice, DType, Result, Storage, Tensor,
};
use half::{bf16, f16};

use crate::utils::slice_ptr_on_stream;

use super::{LoraSlotDescriptor, RoutedLoraCudaWeightTable};

/// One linear site's descriptors, indexed by resident slot.
pub(super) struct LinearSlotTable {
    pub(super) descriptors: CudaSlice<LoraSlotDescriptor>,
    pub(super) dtype: DType,
    pub(super) max_rank: usize,
}

/// One expert site's gate, up and down descriptors, each indexed by resident slot.
pub(super) struct ExpertSlotTable {
    pub(super) table: RoutedLoraCudaWeightTable,
    pub(super) dtype: DType,
    pub(super) gate_up_rank: usize,
    pub(super) down_rank: usize,
}

type SiteTables<T> = Mutex<HashMap<u32, Option<Arc<T>>>>;

/// Device slot tables of one resident set, built on a site's first forward and never rewritten.
#[derive(Default)]
pub(super) struct ResidentCudaTables {
    linear: SiteTables<LinearSlotTable>,
    expert: SiteTables<ExpertSlotTable>,
    uploads: AtomicUsize,
}

fn site_table<T>(
    tables: &SiteTables<T>,
    uploads: &AtomicUsize,
    site_id: u32,
    device: &CudaDevice,
    build: impl FnOnce() -> Result<Option<T>>,
) -> Result<Option<Arc<T>>> {
    let mut tables = tables.lock().expect("LoRA slot tables poisoned");
    if let Some(table) = tables.get(&site_id) {
        return Ok(table.clone());
    }
    if crate::cuda_memory::stream_capturing(device) {
        candle_core::bail!("LoRA slot table cannot be uploaded while capturing a CUDA graph");
    }
    let table = build()?.map(Arc::new);
    uploads.fetch_add(usize::from(table.is_some()), Ordering::Relaxed);
    tables.insert(site_id, table.clone());
    Ok(table)
}

impl ResidentCudaTables {
    pub(super) fn linear(
        &self,
        site_id: u32,
        device: &CudaDevice,
        build: impl FnOnce() -> Result<Option<LinearSlotTable>>,
    ) -> Result<Option<Arc<LinearSlotTable>>> {
        site_table(&self.linear, &self.uploads, site_id, device, build)
    }

    pub(super) fn expert(
        &self,
        site_id: u32,
        device: &CudaDevice,
        build: impl FnOnce() -> Result<Option<ExpertSlotTable>>,
    ) -> Result<Option<Arc<ExpertSlotTable>>> {
        site_table(&self.expert, &self.uploads, site_id, device, build)
    }

    /// Built tables and the uploads that produced them.
    pub(super) fn stats(&self) -> (usize, usize) {
        let linear = self.linear.lock().expect("LoRA slot tables poisoned");
        let expert = self.expert.lock().expect("LoRA slot tables poisoned");
        (
            linear.values().flatten().count() + expert.values().flatten().count(),
            self.uploads.load(Ordering::Relaxed),
        )
    }
}

/// Device address of a contiguous CUDA tensor, or None when it has no stable one.
pub(super) fn tensor_ptr(tensor: &Tensor, stream: &CudaStream) -> Result<Option<u64>> {
    if !tensor.is_contiguous() {
        return Ok(None);
    }
    let (storage, layout) = tensor.storage_and_layout();
    let Storage::Cuda(storage) = &*storage else {
        return Ok(None);
    };
    let offset = layout.start_offset();
    let pointer = match tensor.dtype() {
        DType::F32 => slice_ptr_on_stream(storage.as_cuda_slice::<f32>()?, offset, stream).0,
        DType::F16 => slice_ptr_on_stream(storage.as_cuda_slice::<f16>()?, offset, stream).0,
        DType::BF16 => slice_ptr_on_stream(storage.as_cuda_slice::<bf16>()?, offset, stream).0,
        DType::U32 => slice_ptr_on_stream(storage.as_cuda_slice::<u32>()?, offset, stream).0,
        _ => return Ok(None),
    };
    Ok(Some(pointer))
}
