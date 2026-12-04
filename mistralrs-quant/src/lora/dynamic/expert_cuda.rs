use std::{
    cell::RefCell,
    collections::HashMap,
    fmt,
    sync::{Arc, Mutex, MutexGuard},
};

use candle_core::{
    cuda::{
        cudarc::driver::{CudaSlice, DeviceRepr},
        CudaDType,
    },
    CpuStorage, CudaDevice, CudaStorage, DType, DeviceLocation, InplaceOp1, Layout, Result,
    Storage, Tensor, WithDType,
};
use half::{bf16, f16};

use crate::utils::{slice_ptr_mut_on_stream, slice_ptr_on_stream};

use super::moe_cuda::prefer_small_batch_direct;
use super::slot_table::{tensor_ptr, ExpertSlotTable};

use super::{
    launch_routed_lora_direct, launch_routed_lora_grouped, LoraExecution, LoraExpertDelta,
    LoraExpertInputMode, LoraExpertProjection, LoraExpertProjectionWeights, LoraExpertSiteHandle,
    LoraGateUpOrder, RoutedLoraAdapterWeight, RoutedLoraCudaMetadata, RoutedLoraCudaWeightTable,
    RoutedLoraDirectLaunch, RoutedLoraGroupedLaunch, RoutedLoraInputMode, RoutedLoraMetadataLayout,
    RoutedLoraProjectionLayout, ROUTED_LORA_MAX_RANK, ROUTED_LORA_WMMA_RANK_CAP,
};

const NAIVE_DIRECT_SPARSITY_FACTOR: usize = 8;
const NATIVE_DIRECT_SHORT_ROUTE_LIMIT: usize = 128;
const NATIVE_DIRECT_CONTRACTION_ROUTE_LIMIT: usize = 512;
const NATIVE_DIRECT_MIN_CONTRACTION_FACTOR: usize = 2;
#[cfg(feature = "cutile")]
const CUTILE_NATIVE_DIRECT_MAX_RANK: usize = 16;
#[cfg(feature = "cutile")]
const CUTILE_NATIVE_DIRECT_MIN_ROUTES: usize = 256;
#[cfg(feature = "cutile")]
const CUTILE_NATIVE_DIRECT_COMPUTE_MAJOR: i32 = 12;
const EXPERT_CUDA_CACHE_CAPACITY: usize = 32;

fn supported_direct_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
}

fn prefer_unsorted_direct(layout: RoutedLoraMetadataLayout, dtype: DType, max_rank: usize) -> bool {
    supported_direct_dtype(dtype)
        && (prefer_small_batch_direct(layout, max_rank)
            || (max_rank <= ROUTED_LORA_WMMA_RANK_CAP
                && layout
                    .num_routes()
                    .checked_mul(NAIVE_DIRECT_SPARSITY_FACTOR)
                    .zip(layout.num_experts().checked_mul(layout.num_adapter_slots()))
                    .is_some_and(|(route_work, pairs)| route_work <= pairs)))
}

#[derive(Clone, Copy)]
struct NativeDirectShape {
    max_rank: usize,
    strongly_contracts_features: bool,
}

fn prefer_native_direct(
    layout: RoutedLoraMetadataLayout,
    dtype: DType,
    shape: NativeDirectShape,
) -> bool {
    prefer_unsorted_direct(layout, dtype, shape.max_rank)
        || (supported_direct_dtype(dtype)
            && shape.max_rank <= ROUTED_LORA_WMMA_RANK_CAP
            && (layout.num_routes() <= NATIVE_DIRECT_SHORT_ROUTE_LIMIT
                || (shape.strongly_contracts_features
                    && layout.num_routes() <= NATIVE_DIRECT_CONTRACTION_ROUTE_LIMIT)))
}

fn strongly_contracts_features(input_features: usize, output_features: usize) -> bool {
    input_features >= output_features.saturating_mul(NATIVE_DIRECT_MIN_CONTRACTION_FACTOR)
}

#[cfg(feature = "cutile")]
fn prefer_native_over_cutile(
    compute_major: i32,
    layout: RoutedLoraMetadataLayout,
    dtype: DType,
    shape: NativeDirectShape,
) -> bool {
    compute_major == CUTILE_NATIVE_DIRECT_COMPUTE_MAJOR
        && dtype == DType::BF16
        && shape.max_rank <= CUTILE_NATIVE_DIRECT_MAX_RANK
        && shape.strongly_contracts_features
        && layout.num_routes() >= CUTILE_NATIVE_DIRECT_MIN_ROUTES
        && layout.num_routes() <= NATIVE_DIRECT_CONTRACTION_ROUTE_LIMIT
}

fn supported_cuda_rank(rank: usize) -> bool {
    rank <= ROUTED_LORA_MAX_RANK
}

fn needs_grouped_metadata(
    layout: RoutedLoraMetadataLayout,
    dtype: DType,
    shape: NativeDirectShape,
    cutile_compute_major: Option<i32>,
) -> bool {
    #[cfg(feature = "cutile")]
    {
        if dtype == DType::BF16
            && !prefer_native_over_cutile(
                cutile_compute_major.expect("cuTile compute capability"),
                layout,
                dtype,
                shape,
            )
        {
            !prefer_unsorted_direct(layout, dtype, shape.max_rank)
        } else {
            !prefer_native_direct(layout, dtype, shape)
        }
    }
    #[cfg(not(feature = "cutile"))]
    {
        let _ = cutile_compute_major;
        !prefer_native_direct(layout, dtype, shape)
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct ResourceKey {
    device: DeviceLocation,
    epoch: u64,
    num_tokens: usize,
    top_k: usize,
    num_experts: usize,
    num_adapter_slots: usize,
}

struct ConfiguredSite {
    execution_id: u64,
    site_id: u32,
    source_topk_ptr: u64,
    capturing: bool,
}

/// Pair-sorted routing state of the grouped kernels for one batch shape and resident epoch.
struct GroupedResources {
    metadata: RoutedLoraCudaMetadata,
    gate_up_scratch: Option<CudaSlice<f32>>,
    down_scratch: Option<CudaSlice<f32>>,
    configured: Option<ConfiguredSite>,
    metadata_builds: usize,
}

#[derive(Default)]
pub(super) struct ExpertCudaCache {
    resources: HashMap<ResourceKey, Arc<Mutex<GroupedResources>>>,
}

impl ExpertCudaCache {
    pub(super) fn len(&self) -> usize {
        self.resources.len()
    }

    /// Cached grouped resources and the metadata builds they ran.
    pub(super) fn stats(&self) -> (usize, usize) {
        (
            self.resources.len(),
            self.resources
                .values()
                .map(|resource| {
                    resource
                        .lock()
                        .expect("expert LoRA CUDA resource poisoned")
                        .metadata_builds
                })
                .sum(),
        )
    }
}

impl fmt::Debug for ExpertCudaCache {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ExpertCudaCache")
            .field("resources", &self.resources.len())
            .finish()
    }
}

fn descriptor(
    weights: &LoraExpertProjectionWeights,
    dtype: DType,
    stream: &candle_core::cuda::cudarc::driver::CudaStream,
) -> Result<Option<RoutedLoraAdapterWeight>> {
    if !supported_cuda_rank(weights.rank())
        || weights.a().dtype() != dtype
        || weights.b().dtype() != dtype
        || weights.scales().dtype() != DType::F32
        || !weights.a().is_contiguous()
        || !weights.b().is_contiguous()
        || !weights.scales().is_contiguous()
    {
        return Ok(None);
    }
    let Some(a) = tensor_ptr(weights.a(), stream)? else {
        return Ok(None);
    };
    let Some(b) = tensor_ptr(weights.b(), stream)? else {
        return Ok(None);
    };
    let Some(scales) = tensor_ptr(weights.scales(), stream)? else {
        return Ok(None);
    };
    let rank = u32::try_from(weights.rank()).map_err(candle_core::Error::wrap)?;
    Ok(Some(RoutedLoraAdapterWeight {
        a,
        b,
        scales,
        rank,
        rank_stride: rank,
        scale: 1.0,
        flags: 0,
    }))
}

const EXPERT_TABLE_PROJECTIONS: [LoraExpertProjection; 3] = [
    LoraExpertProjection::Gate,
    LoraExpertProjection::Up,
    LoraExpertProjection::Down,
];

// None when a resident adapter at the site has a layout the kernels cannot read.
fn build_slot_table(
    execution: &LoraExecution,
    site: &LoraExpertSiteHandle,
    dtype: DType,
    device: &CudaDevice,
) -> Result<Option<ExpertSlotTable>> {
    let capacity = execution.resident().capacity();
    let stream = device.cuda_stream();
    let mut descriptors =
        vec![RoutedLoraAdapterWeight::empty(); EXPERT_TABLE_PROJECTIONS.len() * capacity];
    let mut ranks = [0usize; EXPERT_TABLE_PROJECTIONS.len()];
    for slot in 0..capacity {
        let Some(adapter) = execution.expert_weights(site, slot as u32)? else {
            continue;
        };
        for (slice, projection) in EXPERT_TABLE_PROJECTIONS.into_iter().enumerate() {
            let Some(weights) = adapter.projection(projection) else {
                continue;
            };
            let Some(descriptor) = descriptor(weights, dtype, &stream)? else {
                return Ok(None);
            };
            descriptors[slice * capacity + slot] = descriptor;
            ranks[slice] = ranks[slice].max(weights.rank());
        }
    }
    Ok(Some(ExpertSlotTable {
        table: RoutedLoraCudaWeightTable::new(
            device,
            &descriptors,
            EXPERT_TABLE_PROJECTIONS.len(),
            capacity,
        )?,
        dtype,
        gate_up_rank: ranks[0].max(ranks[1]),
        down_rank: ranks[2],
    }))
}

fn normalize_topk(topk_ids: &Tensor) -> Result<Option<Tensor>> {
    if !topk_ids.device().is_cuda() {
        return Ok(None);
    }
    let topk_ids = if topk_ids.dtype() == DType::U32 {
        topk_ids.clone()
    } else {
        topk_ids.to_dtype(DType::U32)?
    };
    Ok(Some(topk_ids.contiguous()?))
}

/// Everything one expert site's launches read, none of it chosen by which adapters a step routes.
struct PreparedSite {
    device: CudaDevice,
    layout: RoutedLoraMetadataLayout,
    table: Arc<ExpertSlotTable>,
    row_slots: Tensor,
    topk_ids: Tensor,
    grouped: Option<Arc<Mutex<GroupedResources>>>,
}

fn grouped_resources(
    execution: &LoraExecution,
    site: &LoraExpertSiteHandle,
    layout: RoutedLoraMetadataLayout,
    device: &CudaDevice,
) -> Result<Arc<Mutex<GroupedResources>>> {
    let key = ResourceKey {
        device: site.device().location(),
        epoch: execution.resident().epoch(),
        num_tokens: layout.num_tokens(),
        top_k: layout.top_k(),
        num_experts: layout.num_experts(),
        num_adapter_slots: layout.num_adapter_slots(),
    };
    let mut cache = execution.expert_cuda_cache();
    if let Some(resource) = cache.resources.get(&key) {
        return Ok(resource.clone());
    }
    super::execution::bail_if_capturing(site.device(), "routed LoRA grouped metadata")?;
    if cache.resources.len() >= EXPERT_CUDA_CACHE_CAPACITY {
        let stale = cache
            .resources
            .keys()
            .find(|cached| cached.epoch != key.epoch)
            .or_else(|| cache.resources.keys().next())
            .copied();
        if let Some(evicted) = stale {
            cache.resources.remove(&evicted);
        }
    }
    let resource = Arc::new(Mutex::new(GroupedResources {
        metadata: RoutedLoraCudaMetadata::new(device, layout)?,
        gate_up_scratch: None,
        down_scratch: None,
        configured: None,
        metadata_builds: 0,
    }));
    cache.resources.insert(key, resource.clone());
    Ok(resource)
}

// Rebuilds the pair-sorted metadata unless this forward already built it for the same routes.
fn configure_grouped(
    resource: &mut GroupedResources,
    execution: &LoraExecution,
    site: &LoraExpertSiteHandle,
    prepared: &PreparedSite,
) -> Result<()> {
    let stream = prepared.device.cuda_stream();
    let site_id = site.id()?;
    let source_topk_ptr = tensor_ptr(&prepared.topk_ids, &stream)?.unwrap_or(0);
    // A warmup build is not part of the graph, so a capture has to record its own.
    let capturing = crate::cuda_memory::stream_capturing(&prepared.device);
    if resource.configured.as_ref().is_some_and(|configured| {
        configured.execution_id == execution.execution_id()
            && configured.site_id == site_id
            && source_topk_ptr != 0
            && configured.source_topk_ptr == source_topk_ptr
            && configured.capturing == capturing
    }) {
        return Ok(());
    }
    let (slots_storage, slots_layout) = prepared.row_slots.storage_and_layout();
    let Storage::Cuda(slots_storage) = &*slots_storage else {
        candle_core::bail!("routed LoRA row slots are not CUDA");
    };
    let (slots_ptr, _slots_guard) = slice_ptr_on_stream(
        slots_storage.as_cuda_slice::<u32>()?,
        slots_layout.start_offset(),
        &stream,
    );
    let (topk_storage, topk_layout) = prepared.topk_ids.storage_and_layout();
    let Storage::Cuda(topk_storage) = &*topk_storage else {
        candle_core::bail!("normalized routed LoRA topk IDs are not CUDA");
    };
    let (topk_ptr, _topk_guard) = slice_ptr_on_stream(
        topk_storage.as_cuda_slice::<u32>()?,
        topk_layout.start_offset(),
        &stream,
    );
    unsafe {
        resource.metadata.build(slots_ptr, topk_ptr)?;
    }
    resource.metadata_builds += 1;
    resource.configured = Some(ConfiguredSite {
        execution_id: execution.execution_id(),
        site_id,
        source_topk_ptr,
        capturing,
    });
    Ok(())
}

fn prepare_site(
    execution: &LoraExecution,
    site: &LoraExpertSiteHandle,
    topk_ids: &Tensor,
    dtype: DType,
) -> Result<Option<PreparedSite>> {
    if !supported_direct_dtype(dtype)
        || !topk_ids.device().is_cuda()
        || site.device().location() != topk_ids.device().location()
        || execution.row_slots().len() != topk_ids.dim(0)?
    {
        return Ok(None);
    }
    let Some(topk_ids) = normalize_topk(topk_ids)? else {
        return Ok(None);
    };
    let (num_tokens, top_k) = topk_ids.dims2()?;
    let device = topk_ids.device().as_cuda_device()?.clone();
    let resident = execution.resident();
    let table = resident.cuda_tables().expert(site.id()?, &device, || {
        build_slot_table(execution, site, dtype, &device)
    })?;
    let Some(table) = table.filter(|table| table.dtype == dtype) else {
        return Ok(None);
    };
    let layout = RoutedLoraMetadataLayout::new(
        num_tokens,
        top_k,
        site.spec().num_experts(),
        resident.capacity(),
    )?;
    let hidden = site.spec().hidden_size();
    let intermediate = site.spec().local_intermediate_size();
    #[cfg(feature = "cutile")]
    let cutile_compute_major = Some(crate::cuda_device::cuda_device_info(&device).major);
    #[cfg(not(feature = "cutile"))]
    let cutile_compute_major = None;
    let needs_metadata = [
        NativeDirectShape {
            max_rank: table.gate_up_rank,
            strongly_contracts_features: strongly_contracts_features(hidden, intermediate),
        },
        NativeDirectShape {
            max_rank: table.down_rank,
            strongly_contracts_features: strongly_contracts_features(intermediate, hidden),
        },
    ]
    .into_iter()
    .filter(|shape| shape.max_rank != 0)
    .any(|shape| needs_grouped_metadata(layout, dtype, shape, cutile_compute_major));
    let row_slots = execution.device_row_slots(topk_ids.device())?;
    let mut prepared = PreparedSite {
        device,
        layout,
        table,
        row_slots,
        topk_ids,
        grouped: None,
    };
    if needs_metadata {
        let resource = grouped_resources(execution, site, layout, &prepared.device)?;
        execution.retain(resource.clone());
        configure_grouped(
            &mut resource.lock().expect("expert LoRA CUDA resource poisoned"),
            execution,
            site,
            &prepared,
        )?;
        prepared.grouped = Some(resource);
    }
    Ok(Some(prepared))
}

fn validate_launch(
    site: &LoraExpertSiteHandle,
    input: &Tensor,
    base_output: &Tensor,
    topk_ids: &Tensor,
    projection: LoraExpertProjection,
    input_mode: LoraExpertInputMode,
    routed_weights: Option<&Tensor>,
) -> Result<bool> {
    let (num_tokens, top_k) = topk_ids.dims2()?;
    let (input_features, output_features) = site.spec().projection_shape(projection);
    let input_shape_ok = match input_mode {
        LoraExpertInputMode::TokenRows => input
            .dims2()
            .is_ok_and(|dims| dims == (num_tokens, input_features)),
        LoraExpertInputMode::RoutedRows => input
            .dims3()
            .is_ok_and(|dims| dims == (num_tokens, top_k, input_features)),
    };
    let weights_ok = routed_weights.is_none_or(|weights| {
        weights.dtype() == DType::F32
            && weights.is_contiguous()
            && weights
                .dims2()
                .is_ok_and(|dims| dims == (num_tokens, top_k))
            && weights.device().location() == input.device().location()
    });
    Ok(input_shape_ok
        && base_output
            .dims3()
            .is_ok_and(|dims| dims == (num_tokens, top_k, output_features))
        && input.is_contiguous()
        && base_output.is_contiguous()
        && weights_ok
        && input.dtype() == base_output.dtype()
        && input.dtype() == site.activation_dtype()
        && input.device().is_cuda()
        && input.device().location() == base_output.device().location()
        && input.device().location() == topk_ids.device().location())
}

fn routed_input_mode(input_mode: LoraExpertInputMode) -> RoutedLoraInputMode {
    match input_mode {
        LoraExpertInputMode::TokenRows => RoutedLoraInputMode::TokenRows,
        LoraExpertInputMode::RoutedRows => RoutedLoraInputMode::RoutedRows,
    }
}

trait RoutedLoraElement: CudaDType + DeviceRepr + WithDType {}

impl RoutedLoraElement for f32 {}
impl RoutedLoraElement for f16 {}
impl RoutedLoraElement for bf16 {}

struct ProjectionRun<'a> {
    input: &'a Tensor,
    base_output: &'a Tensor,
    routed_weights: Option<&'a Tensor>,
    input_mode: RoutedLoraInputMode,
    input_features: usize,
    output_features: usize,
    output_row_stride: usize,
    output_slice_stride: usize,
    // Only the direct kernel strides its output columns, so anything but 1 needs a decode-sized batch.
    output_column_stride: usize,
    num_slices: usize,
    max_rank: usize,
    weight_slice_offset: usize,
    in_place: bool,
}

struct ProjectionCudaContext<'a> {
    prepared: &'a PreparedSite,
    grouped: Option<MutexGuard<'a, GroupedResources>>,
    projection: LoraExpertProjection,
}

fn launch_projection<T: RoutedLoraElement>(
    context: &mut ProjectionCudaContext<'_>,
    run: &ProjectionRun<'_>,
    output_storage: &mut CudaStorage,
    output_layout: &Layout,
) -> Result<()> {
    let prepared = context.prepared;
    let device = &prepared.device;
    let table = &prepared.table.table;
    let metadata_layout = prepared.layout;
    let projection_layout = RoutedLoraProjectionLayout::new(
        run.input_features,
        run.output_features,
        run.output_row_stride,
        run.output_slice_stride,
        run.num_slices,
        run.max_rank,
        run.input_mode,
    )?;
    let (input_storage, input_layout) = run.input.storage_and_layout();
    let Storage::Cuda(input_storage) = &*input_storage else {
        candle_core::bail!("routed LoRA input storage is not CUDA");
    };
    let input_slice = input_storage.as_cuda_slice::<T>()?;
    if !output_layout.is_contiguous() {
        candle_core::bail!("routed LoRA output storage is not contiguous");
    }
    let output = output_storage.as_cuda_slice_mut::<T>()?;

    let stream = device.cuda_stream();
    let (input_ptr, _input_guard) =
        slice_ptr_on_stream(input_slice, input_layout.start_offset(), &stream);
    let (output_ptr, output_guard) =
        slice_ptr_mut_on_stream(output, output_layout.start_offset(), &stream);
    let (slots_storage, slots_layout) = prepared.row_slots.storage_and_layout();
    let Storage::Cuda(slots_storage) = &*slots_storage else {
        candle_core::bail!("routed LoRA row slots are not CUDA");
    };
    let slots_slice = slots_storage.as_cuda_slice::<u32>()?;
    let (token_slots_ptr, _token_slots_guard) =
        slice_ptr_on_stream(slots_slice, slots_layout.start_offset(), &stream);
    let (topk_storage, topk_layout) = prepared.topk_ids.storage_and_layout();
    let Storage::Cuda(topk_storage) = &*topk_storage else {
        candle_core::bail!("normalized routed LoRA topk IDs are not CUDA");
    };
    let topk_slice = topk_storage.as_cuda_slice::<u32>()?;
    let (topk_ptr, _topk_guard) =
        slice_ptr_on_stream(topk_slice, topk_layout.start_offset(), &stream);
    let routed_storage = run.routed_weights.map(Tensor::storage_and_layout);
    let (routed_weights_ptr, _routed_weights_guard) = match &routed_storage {
        Some((storage, layout)) => {
            let Storage::Cuda(storage) = &**storage else {
                candle_core::bail!("validated routed LoRA weights are not CUDA");
            };
            let (pointer, guard) = slice_ptr_on_stream(
                storage.as_cuda_slice::<f32>()?,
                layout.start_offset(),
                &stream,
            );
            (pointer, Some(guard))
        }
        None => (0, None),
    };

    let native_shape = NativeDirectShape {
        max_rank: run.max_rank,
        strongly_contracts_features: strongly_contracts_features(
            projection_layout.input_features(),
            projection_layout.output_features(),
        ),
    };
    #[cfg(feature = "cutile")]
    let native_over_cutile = prefer_native_over_cutile(
        crate::cuda_device::cuda_device_info(device).major,
        metadata_layout,
        run.input.dtype(),
        native_shape,
    );
    #[cfg(feature = "cutile")]
    let use_direct = prefer_unsorted_direct(metadata_layout, run.input.dtype(), run.max_rank);

    unsafe {
        #[cfg(feature = "cutile")]
        let cutile_launched = if run.input.dtype() != DType::BF16 || native_over_cutile {
            false
        } else if use_direct && !prefer_small_batch_direct(metadata_layout, run.max_rank) {
            matches!(
                crate::cutile::try_cutile_routed_lora_no_sort(
                    device,
                    metadata_layout,
                    Some((slots_slice, slots_layout.start_offset())),
                    topk_slice,
                    topk_layout.start_offset(),
                    table,
                    crate::cutile::CutileRoutedLoraLaunch {
                        input: input_ptr,
                        output: output_ptr,
                        route_input_rows: 0,
                        route_output_rows: 0,
                        route_output_scales: routed_weights_ptr,
                        dtype: run.input.dtype(),
                        projection: projection_layout,
                        weight_slice_offset: run.weight_slice_offset,
                    },
                )?,
                crate::cutile::CutileRoutedLoraStatus::Launched
            )
        } else if !use_direct {
            matches!(
                crate::cutile::try_cutile_routed_lora(
                    device,
                    &context
                        .grouped
                        .as_ref()
                        .expect("grouped routed LoRA metadata")
                        .metadata,
                    table,
                    crate::cutile::CutileRoutedLoraLaunch {
                        input: input_ptr,
                        output: output_ptr,
                        route_input_rows: 0,
                        route_output_rows: 0,
                        route_output_scales: routed_weights_ptr,
                        dtype: run.input.dtype(),
                        projection: projection_layout,
                        weight_slice_offset: run.weight_slice_offset,
                    },
                )?,
                crate::cutile::CutileRoutedLoraStatus::Launched
            )
        } else {
            false
        };
        #[cfg(not(feature = "cutile"))]
        let cutile_launched = false;

        if !cutile_launched {
            if prefer_native_direct(metadata_layout, run.input.dtype(), native_shape) {
                let launch = RoutedLoraDirectLaunch {
                    input: input_ptr,
                    output: output_ptr,
                    token_adapter_slots: token_slots_ptr,
                    topk_expert_ids: topk_ptr,
                    route_input_rows: 0,
                    route_output_rows: 0,
                    route_output_scales: routed_weights_ptr,
                    dtype: run.input.dtype(),
                    metadata: metadata_layout,
                    projection: projection_layout,
                    weight_slice_offset: run.weight_slice_offset,
                    output_splits: None,
                    output_column_stride: run.output_column_stride,
                };
                launch_routed_lora_direct(table, launch)?;
            } else {
                let grouped = context
                    .grouped
                    .as_mut()
                    .expect("grouped routed LoRA metadata");
                let GroupedResources {
                    metadata,
                    gate_up_scratch,
                    down_scratch,
                    ..
                } = &mut **grouped;
                let scratch = match context.projection {
                    LoraExpertProjection::Gate | LoraExpertProjection::Up => gate_up_scratch,
                    LoraExpertProjection::Down => down_scratch,
                };
                let scratch_elements =
                    metadata_layout.hidden_elements(run.num_slices, run.max_rank)?;
                if scratch
                    .as_ref()
                    .is_none_or(|scratch| scratch.len() < scratch_elements)
                {
                    super::execution::bail_if_capturing(
                        run.input.device(),
                        "routed LoRA grouped scratch",
                    )?;
                    *scratch = Some(device.alloc::<f32>(scratch_elements)?);
                }
                let (hidden_ptr, hidden_guard) = scratch
                    .as_mut()
                    .map(|scratch| slice_ptr_mut_on_stream(scratch, 0, &stream))
                    .map(|(pointer, guard)| (pointer, Some(guard)))
                    .unwrap_or((0, None));
                launch_routed_lora_grouped(
                    metadata,
                    table,
                    RoutedLoraGroupedLaunch {
                        input: input_ptr,
                        hidden: hidden_ptr,
                        output: output_ptr,
                        route_input_rows: 0,
                        route_output_rows: 0,
                        route_output_scales: routed_weights_ptr,
                        dtype: run.input.dtype(),
                        projection: projection_layout,
                        weight_slice_offset: run.weight_slice_offset,
                    },
                )?;
                drop(hidden_guard);
            }
        }
    }
    drop(output_guard);
    Ok(())
}

struct RoutedLoraInplace<'a> {
    context: RefCell<ProjectionCudaContext<'a>>,
    run: &'a ProjectionRun<'a>,
}

impl InplaceOp1 for RoutedLoraInplace<'_> {
    fn name(&self) -> &'static str {
        "routed-lora-inplace"
    }

    fn cpu_fwd(&self, _storage: &mut CpuStorage, _layout: &Layout) -> Result<()> {
        candle_core::bail!("routed LoRA in-place accumulation requires CUDA storage")
    }

    fn cuda_fwd(&self, storage: &mut CudaStorage, layout: &Layout) -> Result<()> {
        let mut context = self.context.borrow_mut();
        match self.run.input.dtype() {
            DType::F32 => launch_projection::<f32>(&mut context, self.run, storage, layout),
            DType::F16 => launch_projection::<f16>(&mut context, self.run, storage, layout),
            DType::BF16 => launch_projection::<bf16>(&mut context, self.run, storage, layout),
            dtype => candle_core::bail!("routed LoRA CUDA does not support {dtype:?}"),
        }
    }
}

fn run_projection(
    prepared: &PreparedSite,
    projection: LoraExpertProjection,
    run: ProjectionRun<'_>,
) -> Result<Tensor> {
    let output = if run.in_place {
        run.base_output.clone()
    } else {
        run.base_output.copy()?
    };
    let context = ProjectionCudaContext {
        prepared,
        grouped: prepared
            .grouped
            .as_ref()
            .map(|grouped| grouped.lock().expect("expert LoRA CUDA resource poisoned")),
        projection,
    };
    output.inplace_op1(&RoutedLoraInplace {
        context: RefCell::new(context),
        run: &run,
    })?;
    Ok(output)
}

pub(super) fn try_add_delta(
    execution: &LoraExecution,
    site: &LoraExpertSiteHandle,
    delta: &LoraExpertDelta<'_>,
    in_place: bool,
) -> Result<Option<Tensor>> {
    let LoraExpertDelta {
        projection,
        input,
        base_output,
        topk_ids,
        routed_weights,
        input_mode,
    } = delta;
    if !validate_launch(
        site,
        input,
        base_output,
        topk_ids,
        *projection,
        *input_mode,
        *routed_weights,
    )? {
        return Ok(None);
    }
    let (_, output_features) = site.spec().projection_shape(*projection);
    let Some(prepared) = prepare_site(execution, site, topk_ids, input.dtype())? else {
        return Ok(None);
    };
    let (max_rank, weight_slice_offset) = match projection {
        LoraExpertProjection::Gate => (prepared.table.gate_up_rank, 0),
        LoraExpertProjection::Up => (prepared.table.gate_up_rank, 1),
        LoraExpertProjection::Down => (prepared.table.down_rank, 2),
    };
    if max_rank == 0 {
        return Ok(Some(base_output.clone()));
    }
    run_projection(
        &prepared,
        *projection,
        ProjectionRun {
            input,
            base_output,
            routed_weights: *routed_weights,
            input_mode: routed_input_mode(*input_mode),
            input_features: input.dim(candle_core::D::Minus1)?,
            output_features,
            output_row_stride: output_features,
            output_slice_stride: 0,
            output_column_stride: 1,
            num_slices: 1,
            max_rank,
            weight_slice_offset,
            in_place,
        },
    )
    .map(Some)
}

fn gate_up_for_kernel(
    site: &LoraExpertSiteHandle,
    base_gate_up: &Tensor,
    topk_ids: &Tensor,
) -> Result<Tensor> {
    let (num_tokens, top_k) = topk_ids.dims2()?;
    let intermediate = site.spec().local_intermediate_size();
    let gate_up = base_gate_up.reshape((num_tokens, top_k, intermediate * 2))?;
    match site.spec().gate_up_order() {
        LoraGateUpOrder::Concatenated => Ok(gate_up),
        LoraGateUpOrder::Interleaved => {
            let gate_up = gate_up.reshape((num_tokens, top_k, intermediate, 2))?;
            let gate = gate_up
                .narrow(candle_core::D::Minus1, 0, 1)?
                .squeeze(candle_core::D::Minus1)?
                .contiguous()?;
            let up = gate_up
                .narrow(candle_core::D::Minus1, 1, 1)?
                .squeeze(candle_core::D::Minus1)?
                .contiguous()?;
            Tensor::cat(&[&gate, &up], candle_core::D::Minus1)
        }
    }
}

fn split_kernel_gate_up(
    site: &LoraExpertSiteHandle,
    gate_up: Tensor,
    topk_ids: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let (num_tokens, top_k) = topk_ids.dims2()?;
    let intermediate = site.spec().local_intermediate_size();
    let gate_up = gate_up.reshape((num_tokens, top_k, intermediate * 2))?;
    Ok((
        gate_up
            .narrow(candle_core::D::Minus1, 0, intermediate)?
            .contiguous()?,
        gate_up
            .narrow(candle_core::D::Minus1, intermediate, intermediate)?
            .contiguous()?,
    ))
}

pub(super) fn try_add_gate_up_delta_combined(
    execution: &LoraExecution,
    site: &LoraExpertSiteHandle,
    input: &Tensor,
    base_gate_up: &Tensor,
    topk_ids: &Tensor,
    in_place: bool,
) -> Result<Option<Tensor>> {
    let output = try_add_gate_up_delta_packed(
        execution,
        site,
        GateUpRun {
            input,
            base_gate_up,
            topk_ids,
            in_place,
            keep_order: false,
        },
    )?;
    Ok(output.map(|(gate_up, _)| gate_up))
}

pub(super) struct GateUpRun<'a> {
    pub(super) input: &'a Tensor,
    pub(super) base_gate_up: &'a Tensor,
    pub(super) topk_ids: &'a Tensor,
    pub(super) in_place: bool,
    /// Lets the result stay in the site's own gate/up order when that saves reordering it.
    pub(super) keep_order: bool,
}

/// The gate/up values with their deltas added, and the order they come back in.
pub(super) fn try_add_gate_up_delta_packed(
    execution: &LoraExecution,
    site: &LoraExpertSiteHandle,
    run: GateUpRun<'_>,
) -> Result<Option<(Tensor, LoraGateUpOrder)>> {
    let GateUpRun {
        input,
        base_gate_up,
        topk_ids,
        in_place,
        keep_order,
    } = run;
    let intermediate = site.spec().local_intermediate_size();
    let expected = topk_ids.elem_count() * intermediate * 2;
    if input.dims2()? != (topk_ids.dim(0)?, site.spec().hidden_size())
        || base_gate_up.elem_count() != expected
        || !input.is_contiguous()
        || !base_gate_up.is_contiguous()
        || input.dtype() != base_gate_up.dtype()
        || input.dtype() != site.activation_dtype()
        || !matches!(input.dtype(), DType::F32 | DType::F16 | DType::BF16)
        || !input.device().is_cuda()
        || input.device().location() != site.device().location()
        || input.device().location() != base_gate_up.device().location()
        || input.device().location() != topk_ids.device().location()
    {
        return Ok(None);
    }
    let Some(prepared) = prepare_site(execution, site, topk_ids, input.dtype())? else {
        return Ok(None);
    };
    let max_rank = prepared.table.gate_up_rank;
    let interleaved = keep_order
        && site.spec().gate_up_order() == LoraGateUpOrder::Interleaved
        && (max_rank == 0 || prefer_small_batch_direct(prepared.layout, max_rank));
    let (base_gate_up, order, output_slice_stride, output_column_stride) = if interleaved {
        (base_gate_up.clone(), LoraGateUpOrder::Interleaved, 1, 2)
    } else {
        let base_gate_up = gate_up_for_kernel(site, base_gate_up, topk_ids)?;
        (base_gate_up, LoraGateUpOrder::Concatenated, intermediate, 1)
    };
    if max_rank == 0 {
        return Ok(Some((base_gate_up, order)));
    }
    let output = run_projection(
        &prepared,
        LoraExpertProjection::Gate,
        ProjectionRun {
            input,
            base_output: &base_gate_up,
            routed_weights: None,
            input_mode: RoutedLoraInputMode::TokenRows,
            input_features: site.spec().hidden_size(),
            output_features: intermediate,
            output_row_stride: intermediate * 2,
            output_slice_stride,
            output_column_stride,
            num_slices: 2,
            max_rank,
            weight_slice_offset: 0,
            in_place,
        },
    )?;
    Ok(Some((output, order)))
}

pub(super) fn try_add_gate_up_delta(
    execution: &LoraExecution,
    site: &LoraExpertSiteHandle,
    input: &Tensor,
    base_gate_up: &Tensor,
    topk_ids: &Tensor,
    in_place: bool,
) -> Result<Option<(Tensor, Tensor)>> {
    try_add_gate_up_delta_combined(execution, site, input, base_gate_up, topk_ids, in_place)?
        .map(|output| split_kernel_gate_up(site, output, topk_ids))
        .transpose()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_dispatch_matches_work_and_projection_boundaries() -> Result<()> {
        let at_limit = RoutedLoraMetadataLayout::new(8, 2, 8, 1)?;
        let over_work_limit = RoutedLoraMetadataLayout::new(17, 1, 8, 1)?;
        let many_routes = RoutedLoraMetadataLayout::new(32, 1, 8, 1)?;
        let low_rank_many_routes = RoutedLoraMetadataLayout::new(64, 2, 8, 1)?;
        let low_rank_over_limit = RoutedLoraMetadataLayout::new(65, 2, 8, 1)?;
        let persistent_arena = RoutedLoraMetadataLayout::new(24, 2, 4, 2)?;
        assert!(prefer_unsorted_direct(at_limit, DType::BF16, 64));
        assert!(!prefer_unsorted_direct(over_work_limit, DType::BF16, 64));
        assert!(!prefer_unsorted_direct(many_routes, DType::F16, 64));
        assert!(prefer_unsorted_direct(low_rank_many_routes, DType::F16, 8));
        assert!(!prefer_unsorted_direct(low_rank_over_limit, DType::F16, 8));
        assert!(prefer_unsorted_direct(at_limit, DType::F32, 17));

        let sparse_rank128 = RoutedLoraMetadataLayout::new(1, 8, 128, 1)?;
        let dense_rank128 = RoutedLoraMetadataLayout::new(1, 8, 8, 1)?;
        assert!(!prefer_small_batch_direct(sparse_rank128, 128));
        assert!(prefer_unsorted_direct(sparse_rank128, DType::BF16, 128));
        assert!(!prefer_unsorted_direct(dense_rank128, DType::BF16, 128));
        assert!(!prefer_unsorted_direct(
            persistent_arena,
            DType::F16,
            ROUTED_LORA_WMMA_RANK_CAP + 1,
        ));

        let native_short = RoutedLoraMetadataLayout::new(16, 8, 128, 4)?;
        let native_contraction_limit = RoutedLoraMetadataLayout::new(64, 8, 128, 4)?;
        let native_over_limit = RoutedLoraMetadataLayout::new(65, 8, 128, 4)?;
        let contraction_shape = NativeDirectShape {
            max_rank: 128,
            strongly_contracts_features: true,
        };
        let expansion_shape = NativeDirectShape {
            max_rank: 128,
            strongly_contracts_features: false,
        };
        let rank129_contraction = NativeDirectShape {
            max_rank: 129,
            ..contraction_shape
        };
        assert!(!prefer_unsorted_direct(
            native_contraction_limit,
            DType::BF16,
            128
        ));
        assert!(prefer_native_direct(
            native_short,
            DType::BF16,
            expansion_shape
        ));
        assert!(prefer_native_direct(
            native_contraction_limit,
            DType::BF16,
            contraction_shape
        ));
        assert!(!prefer_native_direct(
            native_contraction_limit,
            DType::BF16,
            expansion_shape
        ));
        assert!(!prefer_native_direct(
            native_over_limit,
            DType::BF16,
            contraction_shape
        ));
        assert!(!prefer_native_direct(
            native_contraction_limit,
            DType::BF16,
            rank129_contraction
        ));
        assert!(strongly_contracts_features(4096, 1536));
        assert!(!strongly_contracts_features(4096, 4096));
        assert!(!strongly_contracts_features(4096, 14336));
        assert!(supported_cuda_rank(ROUTED_LORA_MAX_RANK));
        assert!(!supported_cuda_rank(ROUTED_LORA_MAX_RANK + 1));
        #[cfg(feature = "cutile")]
        assert!(needs_grouped_metadata(
            native_contraction_limit,
            DType::BF16,
            contraction_shape,
            Some(8)
        ));
        #[cfg(feature = "cutile")]
        assert!(!needs_grouped_metadata(
            native_contraction_limit,
            DType::F16,
            contraction_shape,
            Some(8)
        ));
        #[cfg(not(feature = "cutile"))]
        assert!(!needs_grouped_metadata(
            native_contraction_limit,
            DType::BF16,
            contraction_shape,
            None
        ));
        assert!(needs_grouped_metadata(
            native_contraction_limit,
            DType::BF16,
            expansion_shape,
            {
                #[cfg(feature = "cutile")]
                {
                    Some(8)
                }
                #[cfg(not(feature = "cutile"))]
                {
                    None
                }
            }
        ));
        #[cfg(feature = "cutile")]
        {
            let rank16_contraction = NativeDirectShape {
                max_rank: 16,
                ..contraction_shape
            };
            let below_cutile_native_limit = RoutedLoraMetadataLayout::new(31, 8, 128, 4)?;
            let at_cutile_native_limit = RoutedLoraMetadataLayout::new(32, 8, 128, 4)?;
            assert!(prefer_native_over_cutile(
                CUTILE_NATIVE_DIRECT_COMPUTE_MAJOR,
                native_contraction_limit,
                DType::BF16,
                rank16_contraction
            ));
            assert!(prefer_native_over_cutile(
                CUTILE_NATIVE_DIRECT_COMPUTE_MAJOR,
                at_cutile_native_limit,
                DType::BF16,
                rank16_contraction
            ));
            assert!(!prefer_native_over_cutile(
                CUTILE_NATIVE_DIRECT_COMPUTE_MAJOR,
                below_cutile_native_limit,
                DType::BF16,
                rank16_contraction
            ));
            assert!(!prefer_native_over_cutile(
                8,
                native_contraction_limit,
                DType::BF16,
                rank16_contraction
            ));
            assert!(!needs_grouped_metadata(
                native_contraction_limit,
                DType::BF16,
                rank16_contraction,
                Some(CUTILE_NATIVE_DIRECT_COMPUTE_MAJOR)
            ));
        }
        Ok(())
    }
}
