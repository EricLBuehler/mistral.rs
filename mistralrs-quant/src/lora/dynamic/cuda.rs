use candle_core::DType;

#[cfg(feature = "cuda")]
use super::{LoraExecution, LoraSiteHandle};

const CUDA_EXPAND_WARPS: usize = 8;
/// Shrink blocks one launch may spread a batch's rank rows over; past it a block walks several rank rows.
const CUDA_SHRINK_BLOCK_BUDGET: usize = 1 << 12;

/// One slot of a linear site's device table. A zero rank leaves the row untouched.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct LoraSlotDescriptor {
    pub a: u64,
    pub b: u64,
    pub rank: u32,
    pub scale: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CudaPlan {
    dtype: DType,
    rows: usize,
    input_features: usize,
    output_features: usize,
}

struct CudaLayout<'a> {
    input_dtype: DType,
    output_dtype: DType,
    input_dims: &'a [usize],
    output_dims: &'a [usize],
    route_rows: usize,
    input_contiguous: bool,
    output_contiguous: bool,
    input_offset: usize,
}

// The kernels load half-precision values as aligned pairs.
fn pair_aligned(dtype: DType, offset: usize) -> bool {
    dtype == DType::F32 || offset.is_multiple_of(2)
}

fn plan_cuda(layout: CudaLayout<'_>) -> Option<CudaPlan> {
    if !matches!(layout.input_dtype, DType::F32 | DType::F16 | DType::BF16)
        || layout.output_dtype != layout.input_dtype
        || !layout.input_contiguous
        || !layout.output_contiguous
        || layout.input_dims.len() < 2
        || layout.input_dims.len() != layout.output_dims.len()
        || !pair_aligned(layout.input_dtype, layout.input_offset)
    {
        return None;
    }

    let rank = layout.input_dims.len();
    if layout.input_dims[..rank - 1] != layout.output_dims[..rank - 1] {
        return None;
    }

    let input_features = layout.input_dims[rank - 1];
    let output_features = layout.output_dims[rank - 1];
    let rows = layout.input_dims[..rank - 1]
        .iter()
        .try_fold(1usize, |rows, dim| rows.checked_mul(*dim))?;
    if rows == 0
        || input_features == 0
        || output_features == 0
        || !input_features.is_multiple_of(2)
        || rows != layout.route_rows
        || input_features > i32::MAX as usize
        || output_features > i32::MAX as usize
    {
        return None;
    }

    Some(CudaPlan {
        dtype: layout.input_dtype,
        rows,
        input_features,
        output_features,
    })
}

struct AdapterLayout<'a> {
    a_dtype: DType,
    b_dtype: DType,
    a_dims: &'a [usize],
    b_dims: &'a [usize],
    a_contiguous: bool,
    b_contiguous: bool,
    a_offset: usize,
    scale: f64,
}

fn adapter_supported(layout: AdapterLayout<'_>, plan: CudaPlan) -> bool {
    if layout.a_dtype != plan.dtype || layout.b_dtype != plan.dtype {
        return false;
    }
    if layout.a_dims.len() != 2
        || layout.b_dims.len() != 2
        || !layout.a_contiguous
        || !layout.b_contiguous
        || !pair_aligned(plan.dtype, layout.a_offset)
    {
        return false;
    }
    let rank = layout.a_dims[0];
    if rank == 0
        || rank > u32::MAX as usize
        || layout.a_dims[1] != plan.input_features
        || layout.b_dims != [plan.output_features, rank]
    {
        return false;
    }
    (layout.scale as f32).is_finite()
}

/// Shrink blocks per row: one per rank row while the batch fits the budget, so decode latency stays one dot deep.
fn shrink_rank_blocks(plan: CudaPlan, max_rank: usize) -> usize {
    (CUDA_SHRINK_BLOCK_BUDGET / plan.rows).clamp(1, max_rank)
}

// Every kernel indexes its grid with an i32 block id.
fn grid_supported(plan: CudaPlan, max_rank: usize) -> bool {
    let blocks_per_row = plan.output_features.div_ceil(CUDA_EXPAND_WARPS);
    max_rank <= i32::MAX as usize
        && plan
            .rows
            .checked_mul(blocks_per_row)
            .is_some_and(|v| v <= i32::MAX as usize)
}

#[cfg(feature = "cuda")]
use candle_core::{
    cuda::{
        cudarc::driver::{sys::CUstream, DevicePtr, DevicePtrMut, DeviceRepr},
        CudaDType,
    },
    CpuStorage, CudaDevice, CudaStorage, InplaceOp1, Layout, Result, Storage, Tensor, WithDType,
};
#[cfg(feature = "cuda")]
use half::{bf16, f16};

#[cfg(feature = "cuda")]
use crate::utils::{slice_ptr_mut_on_stream, slice_ptr_on_stream};

#[cfg(feature = "cuda")]
use super::slot_table::{tensor_ptr, LinearSlotTable};

#[cfg(feature = "cuda")]
unsafe impl DeviceRepr for LoraSlotDescriptor {}

/// Arguments of one shrink and expand launch pair.
#[cfg(feature = "cuda")]
#[repr(C)]
pub(super) struct DynamicLoraLaunch {
    input: u64,
    table: u64,
    row_slots: u64,
    hidden: u64,
    output: u64,
    rows: i32,
    num_slots: i32,
    input_features: i32,
    output_features: i32,
    max_rank: i32,
    rank_blocks: i32,
}

#[cfg(feature = "cuda")]
trait CudaLoraElement: CudaDType + DeviceRepr + WithDType {
    unsafe fn launch(args: &DynamicLoraLaunch, stream: CUstream) -> i32;

    // The reference math scales in the activation dtype.
    fn rounded_scale(scale: f64) -> f32;
}

#[cfg(feature = "cuda")]
impl CudaLoraElement for f16 {
    fn rounded_scale(scale: f64) -> f32 {
        <f16 as WithDType>::from_f64(scale).to_f32()
    }

    unsafe fn launch(args: &DynamicLoraLaunch, stream: CUstream) -> i32 {
        super::cuda_ffi::launch_dynamic_lora_f16(args, stream)
    }
}

#[cfg(feature = "cuda")]
impl CudaLoraElement for bf16 {
    fn rounded_scale(scale: f64) -> f32 {
        <bf16 as WithDType>::from_f64(scale).to_f32()
    }

    unsafe fn launch(args: &DynamicLoraLaunch, stream: CUstream) -> i32 {
        super::cuda_ffi::launch_dynamic_lora_bf16(args, stream)
    }
}

#[cfg(feature = "cuda")]
impl CudaLoraElement for f32 {
    fn rounded_scale(scale: f64) -> f32 {
        <f32 as WithDType>::from_f64(scale)
    }

    unsafe fn launch(args: &DynamicLoraLaunch, stream: CUstream) -> i32 {
        super::cuda_ffi::launch_dynamic_lora_f32(args, stream)
    }
}

#[cfg(feature = "cuda")]
fn slot_descriptor<T: CudaLoraElement>(
    weights: &super::LoraWeights,
    plan: CudaPlan,
    device: &CudaDevice,
) -> Result<Option<LoraSlotDescriptor>> {
    let location = candle_core::DeviceLocation::Cuda {
        gpu_id: device.cuda_stream().context().ordinal(),
    };
    if weights.a.device().location() != location
        || weights.b.device().location() != location
        || !adapter_supported(
            AdapterLayout {
                a_dtype: weights.a.dtype(),
                b_dtype: weights.b.dtype(),
                a_dims: weights.a.dims(),
                b_dims: weights.b.dims(),
                a_contiguous: weights.a.is_contiguous(),
                b_contiguous: weights.b.is_contiguous(),
                a_offset: weights.a.layout().start_offset(),
                scale: weights.scale,
            },
            plan,
        )
    {
        return Ok(None);
    }
    let stream = device.cuda_stream();
    let (Some(a), Some(b)) = (
        tensor_ptr(&weights.a, &stream)?,
        tensor_ptr(&weights.b, &stream)?,
    ) else {
        return Ok(None);
    };
    Ok(Some(LoraSlotDescriptor {
        a,
        b,
        rank: weights.a.dim(0)? as u32,
        scale: T::rounded_scale(weights.scale),
    }))
}

// None when a resident adapter at the site has a layout the kernel cannot read.
#[cfg(feature = "cuda")]
fn build_slot_table<T: CudaLoraElement>(
    execution: &LoraExecution,
    site: &LoraSiteHandle,
    plan: CudaPlan,
    device: &CudaDevice,
) -> Result<Option<LinearSlotTable>> {
    let resident = execution.resident();
    let mut descriptors = vec![LoraSlotDescriptor::default(); resident.capacity()];
    for (slot, descriptor) in descriptors.iter_mut().enumerate() {
        let Some(weights) = execution.weights(site, slot as u32)? else {
            continue;
        };
        let Some(built) = slot_descriptor::<T>(weights, plan, device)? else {
            return Ok(None);
        };
        *descriptor = built;
    }
    let max_rank = descriptors
        .iter()
        .map(|descriptor| descriptor.rank as usize)
        .max()
        .unwrap_or(0);
    let mut table = unsafe { device.alloc::<LoraSlotDescriptor>(descriptors.len())? };
    device.memcpy_htod(&descriptors, &mut table)?;
    Ok(Some(LinearSlotTable {
        descriptors: table,
        dtype: plan.dtype,
        max_rank,
    }))
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
struct CudaRun<'a> {
    device: &'a CudaDevice,
    input: &'a Tensor,
    row_slots: &'a Tensor,
    table: &'a LinearSlotTable,
    plan: CudaPlan,
}

#[cfg(feature = "cuda")]
fn run_cuda<T: CudaLoraElement>(
    run: &CudaRun<'_>,
    output: &mut CudaStorage,
    output_layout: &Layout,
) -> Result<()> {
    let CudaRun {
        device,
        input,
        row_slots,
        table,
        plan,
    } = *run;
    let (input_storage, input_layout) = input.storage_and_layout();
    let Storage::Cuda(input_storage) = &*input_storage else {
        candle_core::bail!("dynamic LoRA CUDA input storage is not CUDA");
    };
    let input_slice = input_storage.as_cuda_slice::<T>()?;
    let output_slice = output.as_cuda_slice_mut::<T>()?;

    let (slots_storage, slots_layout) = row_slots.storage_and_layout();
    let Storage::Cuda(slots_storage) = &*slots_storage else {
        candle_core::bail!("dynamic LoRA CUDA row slots are not CUDA");
    };
    let slots_slice = slots_storage.as_cuda_slice::<u32>()?;

    let stream = device.cuda_stream();
    let (input_ptr, _input_guard) =
        slice_ptr_on_stream(input_slice, input_layout.start_offset(), &stream);
    let (slots_ptr, _slots_guard) =
        slice_ptr_on_stream(slots_slice, slots_layout.start_offset(), &stream);
    let (table_ptr, _table_guard) = table.descriptors.device_ptr(&stream);
    let mut hidden = unsafe { device.alloc::<T>(plan.rows * table.max_rank)? };
    let (hidden_ptr, hidden_guard) = hidden.device_ptr_mut(&stream);
    let (output_ptr, output_guard) =
        slice_ptr_mut_on_stream(output_slice, output_layout.start_offset(), &stream);
    let status = unsafe {
        T::launch(
            &DynamicLoraLaunch {
                input: input_ptr,
                table: table_ptr,
                row_slots: slots_ptr,
                hidden: hidden_ptr,
                output: output_ptr,
                rows: plan.rows as i32,
                num_slots: table.descriptors.len() as i32,
                input_features: plan.input_features as i32,
                output_features: plan.output_features as i32,
                max_rank: table.max_rank as i32,
                rank_blocks: shrink_rank_blocks(plan, table.max_rank) as i32,
            },
            stream.cu_stream(),
        )
    };
    drop(hidden_guard);
    drop(output_guard);
    if status != 0 {
        candle_core::bail!("dynamic LoRA CUDA kernel launch failed with CUDA error {status}");
    }
    Ok(())
}

#[cfg(feature = "cuda")]
struct LinearLoraInplace<'a>(CudaRun<'a>);

#[cfg(feature = "cuda")]
impl InplaceOp1 for LinearLoraInplace<'_> {
    fn name(&self) -> &'static str {
        "dynamic-lora-inplace"
    }

    fn cpu_fwd(&self, _storage: &mut CpuStorage, _layout: &Layout) -> Result<()> {
        candle_core::bail!("dynamic LoRA in-place accumulation requires CUDA storage")
    }

    fn cuda_fwd(&self, storage: &mut CudaStorage, layout: &Layout) -> Result<()> {
        match self.0.plan.dtype {
            DType::F16 => run_cuda::<f16>(&self.0, storage, layout),
            DType::BF16 => run_cuda::<bf16>(&self.0, storage, layout),
            _ => run_cuda::<f32>(&self.0, storage, layout),
        }
    }
}

// The in-place launch reads `input` while it writes `output`.
#[cfg(feature = "cuda")]
fn buffers_overlap(input: &Tensor, output: &Tensor, device: &CudaDevice) -> Result<bool> {
    let stream = device.cuda_stream();
    let (Some(input_ptr), Some(output_ptr)) =
        (tensor_ptr(input, &stream)?, tensor_ptr(output, &stream)?)
    else {
        return Ok(true);
    };
    let bytes = |tensor: &Tensor| (tensor.elem_count() * tensor.dtype().size_in_bytes()) as u64;
    Ok(input_ptr < output_ptr + bytes(output) && output_ptr < input_ptr + bytes(input))
}

// A view the kernels cannot read directly is copied on the device, which a capture records too.
#[cfg(feature = "cuda")]
fn kernel_input(input: &Tensor) -> Result<Tensor> {
    if !input.is_contiguous() {
        return input.contiguous();
    }
    if pair_aligned(input.dtype(), input.layout().start_offset()) {
        Ok(input.clone())
    } else {
        input.copy()
    }
}

/// Adds every row's adapter delta in `base_output`'s own buffer; None leaves it untouched for the reference math.
#[cfg(feature = "cuda")]
pub(crate) fn try_add_delta_cuda(
    execution: &LoraExecution,
    site: &LoraSiteHandle,
    input: &Tensor,
    base_output: &Tensor,
) -> Result<Option<Tensor>> {
    if !input.device().is_cuda()
        || base_output.device().location() != input.device().location()
        || !matches!(input.dtype(), DType::F32 | DType::F16 | DType::BF16)
        || base_output.dtype() != input.dtype()
    {
        return Ok(None);
    }
    let input = &kernel_input(input)?;
    let output = base_output.contiguous()?;
    let Some(plan) = plan_cuda(CudaLayout {
        input_dtype: input.dtype(),
        output_dtype: output.dtype(),
        input_dims: input.dims(),
        output_dims: output.dims(),
        route_rows: execution.row_slots().len(),
        input_contiguous: input.is_contiguous(),
        output_contiguous: output.is_contiguous(),
        input_offset: input.layout().start_offset(),
    }) else {
        return Ok(None);
    };

    let device = input.device().as_cuda_device()?;
    if buffers_overlap(input, &output, device)? {
        return Ok(None);
    }
    let table = execution
        .resident()
        .cuda_tables()
        .linear(site.id()?, device, || match plan.dtype {
            DType::F16 => build_slot_table::<f16>(execution, site, plan, device),
            DType::BF16 => build_slot_table::<bf16>(execution, site, plan, device),
            _ => build_slot_table::<f32>(execution, site, plan, device),
        })?;
    let Some(table) =
        table.filter(|table| table.dtype == plan.dtype && grid_supported(plan, table.max_rank))
    else {
        return Ok(None);
    };
    if table.max_rank == 0 {
        return Ok(Some(output));
    }
    let row_slots = execution.device_row_slots(input.device())?;
    output.inplace_op1(&LinearLoraInplace(CudaRun {
        device,
        input,
        row_slots: &row_slots,
        table: &table,
        plan,
    }))?;
    Ok(Some(output))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cuda_layout<'a>(
        dtype: DType,
        input_dims: &'a [usize],
        output_dims: &'a [usize],
        route_rows: usize,
    ) -> CudaLayout<'a> {
        CudaLayout {
            input_dtype: dtype,
            output_dtype: dtype,
            input_dims,
            output_dims,
            route_rows,
            input_contiguous: true,
            output_contiguous: true,
            input_offset: 0,
        }
    }

    #[test]
    fn slot_descriptor_abi_matches_cuda() {
        assert_eq!(std::mem::size_of::<LoraSlotDescriptor>(), 24);
        assert_eq!(std::mem::align_of::<LoraSlotDescriptor>(), 8);
        assert_eq!(std::mem::offset_of!(LoraSlotDescriptor, rank), 16);
        assert_eq!(std::mem::offset_of!(LoraSlotDescriptor, scale), 20);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn launch_abi_matches_cuda() {
        assert_eq!(std::mem::size_of::<DynamicLoraLaunch>(), 64);
        assert_eq!(std::mem::offset_of!(DynamicLoraLaunch, rows), 40);
        assert_eq!(std::mem::offset_of!(DynamicLoraLaunch, rank_blocks), 60);
    }

    #[test]
    fn cuda_dispatch_accepts_decode_and_prefill_inputs() {
        let rank_two = plan_cuda(cuda_layout(DType::F16, &[4, 4096], &[4, 11008], 4));
        assert_eq!(
            rank_two,
            Some(CudaPlan {
                dtype: DType::F16,
                rows: 4,
                input_features: 4096,
                output_features: 11008,
            })
        );
        assert!(plan_cuda(cuda_layout(DType::BF16, &[4, 1, 4096], &[4, 1, 11008], 4,)).is_some());
        assert!(plan_cuda(cuda_layout(DType::F16, &[4, 2, 4096], &[4, 2, 11008], 8,)).is_some());
        assert!(plan_cuda(cuda_layout(DType::F32, &[4, 4096], &[4, 4096], 4,)).is_some());
    }

    #[test]
    fn cuda_dispatch_rejects_dtype_and_layout_mismatches() {
        assert!(plan_cuda(cuda_layout(DType::F64, &[4, 4096], &[4, 4096], 4,)).is_none());
        assert!(plan_cuda(cuda_layout(DType::F16, &[4, 4095], &[4, 4096], 4)).is_none());

        let mut non_contiguous = cuda_layout(DType::F16, &[4, 4096], &[4, 4096], 4);
        non_contiguous.input_contiguous = false;
        assert!(plan_cuda(non_contiguous).is_none());

        let mut unaligned = cuda_layout(DType::F16, &[4, 4096], &[4, 4096], 4);
        unaligned.input_offset = 1;
        assert!(plan_cuda(unaligned).is_none());
        let mut unpaired = cuda_layout(DType::F32, &[4, 4096], &[4, 4096], 4);
        unpaired.input_offset = 1;
        assert!(plan_cuda(unpaired).is_some());
        assert!(plan_cuda(cuda_layout(DType::F16, &[4, 4096], &[4, 4096], 3,)).is_none());
    }

    fn adapter_layout<'a>(a_dims: &'a [usize], b_dims: &'a [usize]) -> AdapterLayout<'a> {
        AdapterLayout {
            a_dtype: DType::F16,
            b_dtype: DType::F16,
            a_dims,
            b_dims,
            a_contiguous: true,
            b_contiguous: true,
            a_offset: 0,
            scale: 1.0,
        }
    }

    #[test]
    fn adapter_dispatch_enforces_shapes_and_scale() {
        let plan = plan_cuda(cuda_layout(DType::F16, &[4, 4096], &[4, 11008], 4))
            .expect("valid CUDA layout");
        assert!(adapter_supported(
            AdapterLayout {
                scale: 0.5,
                ..adapter_layout(&[1024, 4096], &[11008, 1024])
            },
            plan
        ));
        assert!(!adapter_supported(
            AdapterLayout {
                b_dtype: DType::BF16,
                ..adapter_layout(&[16, 4096], &[11008, 16])
            },
            plan,
        ));
        assert!(!adapter_supported(
            adapter_layout(&[16, 4096], &[11008, 8]),
            plan
        ));
        assert!(!adapter_supported(
            AdapterLayout {
                a_offset: 1,
                ..adapter_layout(&[16, 4096], &[11008, 16])
            },
            plan,
        ));
        assert!(!adapter_supported(
            AdapterLayout {
                scale: f64::MAX,
                ..adapter_layout(&[16, 4096], &[11008, 16])
            },
            plan,
        ));
    }

    #[test]
    fn grid_does_not_grow_with_the_table_rank() {
        let plan = |rows| {
            plan_cuda(cuda_layout(DType::F16, &[rows, 4096], &[rows, 11008], rows))
                .expect("valid CUDA layout")
        };
        assert!(grid_supported(plan(4), 4096));
        assert!(grid_supported(plan(1 << 20), 16));
        assert!(grid_supported(plan(1 << 20), 4096));
        assert!(!grid_supported(plan(1 << 21), 16));
    }

    #[test]
    fn shrink_blocks_follow_the_batch_size() {
        let plan = |rows| {
            plan_cuda(cuda_layout(
                DType::BF16,
                &[rows, 4096],
                &[rows, 11008],
                rows,
            ))
            .expect("valid CUDA layout")
        };
        assert_eq!(shrink_rank_blocks(plan(1), 256), 256);
        assert_eq!(
            shrink_rank_blocks(plan(CUDA_SHRINK_BLOCK_BUDGET / 8), 256),
            8
        );
        assert_eq!(shrink_rank_blocks(plan(CUDA_SHRINK_BLOCK_BUDGET / 8), 4), 4);
        assert_eq!(
            shrink_rank_blocks(plan(CUDA_SHRINK_BLOCK_BUDGET * 2), 256),
            1
        );
    }

    #[cfg(feature = "cuda")]
    fn cuda_tensor(
        data: &[f32],
        shape: &[usize],
        dtype: DType,
        device: &candle_core::Device,
    ) -> candle_core::Result<Tensor> {
        Tensor::from_vec(data.to_vec(), shape.to_vec(), device)?.to_dtype(dtype)
    }

    #[cfg(feature = "cuda")]
    fn ramp(len: usize, period: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|index| ((index % period) as f32 - (period / 2) as f32) * scale)
            .collect()
    }

    #[cfg(feature = "cuda")]
    const TEST_INPUT: usize = 8;
    #[cfg(feature = "cuda")]
    const TEST_OUTPUT: usize = 11;
    #[cfg(feature = "cuda")]
    const TEST_LOW_RANK: usize = 2;
    #[cfg(feature = "cuda")]
    const TEST_HIGH_RANK: usize = 29;
    // Past one warp of expand lanes.
    #[cfg(feature = "cuda")]
    const TEST_WIDE_RANK: usize = 40;
    #[cfg(feature = "cuda")]
    const TEST_DTYPES: [DType; 3] = [DType::F16, DType::BF16, DType::F32];

    #[cfg(feature = "cuda")]
    struct TestShape {
        input: usize,
        output: usize,
    }

    #[cfg(feature = "cuda")]
    const SMALL_SHAPE: TestShape = TestShape {
        input: TEST_INPUT,
        output: TEST_OUTPUT,
    };
    // Wide enough that every thread sums several pairs.
    #[cfg(feature = "cuda")]
    const WIDE_SHAPE: TestShape = TestShape {
        input: 1536,
        output: 197,
    };

    #[cfg(feature = "cuda")]
    fn shaped_weights(
        shape: &TestShape,
        rank: usize,
        scale: f64,
        dtype: DType,
        device: &candle_core::Device,
    ) -> candle_core::Result<super::super::LoraWeights> {
        super::super::LoraWeights::new(
            cuda_tensor(
                &ramp(rank * shape.input, 7, 0.125),
                &[rank, shape.input],
                dtype,
                device,
            )?,
            cuda_tensor(
                &ramp(shape.output * rank, 5, 0.25),
                &[shape.output, rank],
                dtype,
                device,
            )?,
            scale,
        )
    }

    #[cfg(feature = "cuda")]
    fn test_weights(
        rank: usize,
        scale: f64,
        dtype: DType,
        device: &candle_core::Device,
    ) -> candle_core::Result<super::super::LoraWeights> {
        shaped_weights(&SMALL_SHAPE, rank, scale, dtype, device)
    }

    #[cfg(feature = "cuda")]
    fn tolerance(dtype: DType) -> f32 {
        match dtype {
            DType::BF16 => 0.03,
            DType::F16 => 0.01,
            _ => 1e-4,
        }
    }

    #[cfg(feature = "cuda")]
    fn assert_close(fast: &Tensor, reference: &Tensor, tolerance: f32) -> candle_core::Result<()> {
        let fast = fast.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let reference = reference
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(fast.len(), reference.len());
        for (fast, reference) in fast.into_iter().zip(reference) {
            assert!(
                (fast - reference).abs() <= tolerance * reference.abs().max(1.0),
                "{fast} != {reference}"
            );
        }
        Ok(())
    }

    // The kernels add into the buffer they are given, so each run gets its own copy of the base.
    #[cfg(feature = "cuda")]
    fn add_delta_cuda(
        execution: &LoraExecution,
        site: &LoraSiteHandle,
        input: &Tensor,
        base: &Tensor,
    ) -> candle_core::Result<Tensor> {
        Ok(try_add_delta_cuda(execution, site, input, &base.copy()?)?
            .expect("supported CUDA layout"))
    }

    // Slots 0 and 1 target the site with different ranks, slot 2 only targets another site.
    #[cfg(feature = "cuda")]
    fn check_cuda_dtype(dtype: DType, device: &candle_core::Device) -> candle_core::Result<()> {
        use super::super::{
            reference::add_delta_reference, LoraLayerRegistry, LoraLinearSpec, LoraSiteKey,
        };

        let registry = LoraLayerRegistry::new();
        let site = registry.register(
            LoraSiteKey::new("proj"),
            LoraLinearSpec::replicated(TEST_INPUT, TEST_OUTPUT),
            dtype,
            device.clone(),
        )?;
        let other_site = registry.register(
            LoraSiteKey::new("other"),
            LoraLinearSpec::replicated(TEST_INPUT, TEST_OUTPUT),
            dtype,
            device.clone(),
        )?;
        registry.finalize()?;
        let sequence_slots = [Some(1), None, Some(0), Some(2), Some(1), None];
        // The longest sequences leave fewer shrink blocks than rank rows.
        let cases = [1, 3, 16, 160]
            .into_iter()
            .flat_map(|length| [TEST_HIGH_RANK, TEST_WIDE_RANK].map(|rank| (length, rank)));
        for (sequence_length, high_rank) in cases {
            let mut execution = LoraExecution::from_sequence_slots(
                registry.runtime_id(),
                &sequence_slots,
                sequence_length,
            );
            execution.insert(&site, 0, test_weights(TEST_LOW_RANK, 1.0, dtype, device)?)?;
            execution.insert(&site, 1, test_weights(high_rank, 0.5, dtype, device)?)?;
            execution.insert(
                &other_site,
                2,
                test_weights(TEST_LOW_RANK, 1.0, dtype, device)?,
            )?;

            let batch = sequence_slots.len();
            let rows = batch * sequence_length;
            let input = cuda_tensor(
                &ramp(rows * TEST_INPUT, 9, 0.5),
                &[batch, sequence_length, TEST_INPUT],
                dtype,
                device,
            )?;
            let base = cuda_tensor(
                &ramp(rows * TEST_OUTPUT, 4, 0.5),
                &[batch, sequence_length, TEST_OUTPUT],
                dtype,
                device,
            )?;
            let fast = add_delta_cuda(&execution, &site, &input, &base)?;
            let reference = add_delta_reference(&execution, &site, &input, base.clone())?;
            assert_close(&fast, &reference, tolerance(dtype))?;

            let fast = fast.to_dtype(DType::F32)?.to_vec3::<f32>()?;
            let base = base.to_dtype(DType::F32)?.to_vec3::<f32>()?;
            for (sequence, slot) in sequence_slots.iter().enumerate() {
                let untouched = fast[sequence] == base[sequence];
                assert_eq!(
                    untouched,
                    matches!(slot, None | Some(2)),
                    "sequence {sequence}"
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_prefill_and_decode_match_reference_for_mixed_slots() -> candle_core::Result<()> {
        let device = candle_core::Device::cuda_if_available(0)?;
        if !device.is_cuda() {
            return Ok(());
        }
        for dtype in TEST_DTYPES {
            check_cuda_dtype(dtype, &device)?;
        }
        Ok(())
    }

    // One batch whose shrink blocks walk several rank rows against the same rows as one-rank-per-block batches.
    #[cfg(feature = "cuda")]
    fn check_tiled_bits(dtype: DType, device: &candle_core::Device) -> candle_core::Result<()> {
        use super::super::{LoraLayerRegistry, LoraLinearSpec, LoraSiteKey};

        const ROW_SLOTS: [Option<u32>; 5] = [Some(1), None, Some(0), Some(1), Some(2)];
        let rows = CUDA_SHRINK_BLOCK_BUDGET / 8 + ROW_SLOTS.len();
        let registry = LoraLayerRegistry::new();
        let site = registry.register(
            LoraSiteKey::new("proj"),
            LoraLinearSpec::replicated(WIDE_SHAPE.input, WIDE_SHAPE.output),
            dtype,
            device.clone(),
        )?;
        registry.finalize()?;
        let row_slots = (0..rows)
            .map(|row| ROW_SLOTS[row % ROW_SLOTS.len()])
            .collect::<Vec<_>>();
        let execution_for = |row_slots: Vec<Option<u32>>| -> candle_core::Result<LoraExecution> {
            let mut execution = LoraExecution::new(registry.runtime_id(), row_slots);
            let weights = |rank, scale| shaped_weights(&WIDE_SHAPE, rank, scale, dtype, device);
            execution.insert(&site, 0, weights(TEST_LOW_RANK, 1.0)?)?;
            execution.insert(&site, 1, weights(TEST_HIGH_RANK, 0.37)?)?;
            Ok(execution)
        };
        let input = cuda_tensor(
            &ramp(rows * WIDE_SHAPE.input, 13, 0.0625),
            &[rows, WIDE_SHAPE.input],
            dtype,
            device,
        )?;
        let base = cuda_tensor(
            &ramp(rows * WIDE_SHAPE.output, 11, 0.5),
            &[rows, WIDE_SHAPE.output],
            dtype,
            device,
        )?;
        let tiled = add_delta_cuda(&execution_for(row_slots.clone())?, &site, &input, &base)?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?;
        let mut per_rank = Vec::with_capacity(rows);
        for start in (0..rows).step_by(ROW_SLOTS.len()) {
            let rows = ROW_SLOTS.len().min(rows - start);
            let execution = execution_for(row_slots[start..start + rows].to_vec())?;
            let output = add_delta_cuda(
                &execution,
                &site,
                &input.narrow(0, start, rows)?,
                &base.narrow(0, start, rows)?,
            )?;
            per_rank.extend(output.to_dtype(DType::F32)?.to_vec2::<f32>()?);
        }
        let bits = |rows: &[Vec<f32>]| {
            rows.iter()
                .flatten()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&tiled), bits(&per_rank), "{dtype:?}");
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn rank_tiled_shrink_matches_the_per_rank_bits() -> candle_core::Result<()> {
        let device = candle_core::Device::cuda_if_available(0)?;
        if !device.is_cuda() {
            return Ok(());
        }
        for dtype in TEST_DTYPES {
            check_tiled_bits(dtype, &device)?;
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn delta_is_added_into_the_base_buffer() -> candle_core::Result<()> {
        use super::super::{LoraLayerRegistry, LoraLinearSpec, LoraSiteKey};

        let device = candle_core::Device::cuda_if_available(0)?;
        if !device.is_cuda() {
            return Ok(());
        }
        let dtype = DType::BF16;
        let registry = LoraLayerRegistry::new();
        let site = registry.register(
            LoraSiteKey::new("proj"),
            LoraLinearSpec::replicated(TEST_INPUT, TEST_INPUT),
            dtype,
            device.clone(),
        )?;
        registry.finalize()?;
        let mut execution = LoraExecution::new(registry.runtime_id(), vec![Some(0), None]);
        let square = TestShape {
            input: TEST_INPUT,
            output: TEST_INPUT,
        };
        execution.insert(
            &site,
            0,
            shaped_weights(&square, TEST_LOW_RANK, 1.0, dtype, &device)?,
        )?;
        let input = cuda_tensor(
            &ramp(2 * TEST_INPUT, 9, 0.5),
            &[2, TEST_INPUT],
            dtype,
            &device,
        )?;
        let base = cuda_tensor(
            &ramp(2 * TEST_INPUT, 4, 0.5),
            &[2, TEST_INPUT],
            dtype,
            &device,
        )?;
        let before = base.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        let alias = base.clone();
        assert!(try_add_delta_cuda(&execution, &site, &input, &base)?.is_some());
        let after = alias.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        assert_ne!(before[0], after[0]);
        assert_eq!(before[1], after[1]);

        // A base output sharing the input's buffer has to take the copying reference path.
        assert!(try_add_delta_cuda(&execution, &site, &input, &input)?.is_none());
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn slot_table_follows_the_resident_set() -> candle_core::Result<()> {
        use super::super::{
            LoraAdapterWeights, LoraExecutionArena, LoraLayerRegistry, LoraLinearSpec, LoraSiteKey,
        };
        use std::sync::Arc;

        let device = candle_core::Device::cuda_if_available(0)?;
        if !device.is_cuda() {
            return Ok(());
        }
        let dtype = DType::BF16;
        let registry = LoraLayerRegistry::new();
        let site = registry.register(
            LoraSiteKey::new("proj"),
            LoraLinearSpec::replicated(TEST_INPUT, TEST_OUTPUT),
            dtype,
            device.clone(),
        )?;
        registry.finalize()?;
        let adapter = |rank, scale| -> candle_core::Result<_> {
            Ok(Arc::new(LoraAdapterWeights::new(
                registry.runtime_id(),
                vec![(site.clone(), test_weights(rank, scale, dtype, &device)?)],
            )?))
        };
        let arena = Arc::new(LoraExecutionArena::with_slot_capacity(4));
        let input = cuda_tensor(
            &ramp(2 * TEST_INPUT, 9, 0.5),
            &[2, TEST_INPUT],
            dtype,
            &device,
        )?;
        let base = cuda_tensor(
            &ramp(2 * TEST_OUTPUT, 4, 0.5),
            &[2, TEST_OUTPUT],
            dtype,
            &device,
        )?;
        let run = |slot| -> candle_core::Result<Tensor> {
            let execution = LoraExecution::new_with_arena(
                registry.runtime_id(),
                vec![Some(slot), None],
                arena.clone(),
            );
            add_delta_cuda(&execution, &site, &input, &base)
        };

        let low_rank = adapter(TEST_LOW_RANK, 1.0)?;
        arena.install_adapter(1, low_rank.clone())?;
        let first_epoch = arena.epoch();
        let first = run(1)?;
        assert_eq!(arena.cuda_stats().weight_table_uploads, 1);
        let _ = run(1)?;
        assert_eq!(arena.cuda_stats().weight_table_uploads, 1);

        arena.release_adapter(1, &low_rank);
        arena.install_adapter(1, adapter(TEST_HIGH_RANK, 0.25)?)?;
        assert_ne!(arena.epoch(), first_epoch);
        let reused = run(1)?;
        let execution = LoraExecution::new_with_arena(
            registry.runtime_id(),
            vec![Some(1), None],
            arena.clone(),
        );
        let reference =
            super::super::reference::add_delta_reference(&execution, &site, &input, base.clone())?;
        assert_close(&reused, &reference, 0.03)?;
        let first = first.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        let reused = reused.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        assert_ne!(first[0], reused[0]);
        assert_eq!(first[1], reused[1]);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_and_fallback_match_at_a_bf16_rounding_boundary() -> candle_core::Result<()> {
        use super::super::{LoraLayerRegistry, LoraLinearSpec, LoraSiteKey, LoraWeights};

        let device = candle_core::Device::cuda_if_available(0)?;
        if !device.is_cuda() {
            return Ok(());
        }
        let registry = LoraLayerRegistry::new();
        let site = registry.register(
            LoraSiteKey::new("proj"),
            LoraLinearSpec::replicated(2, 1),
            DType::BF16,
            device.clone(),
        )?;
        registry.finalize()?;
        let input = cuda_tensor(&[1., 1.], &[1, 2], DType::BF16, &device)?;
        let base = cuda_tensor(&[0.], &[1, 1], DType::BF16, &device)?;
        let aligned_a = cuda_tensor(&[1., 1. / 256.], &[1, 2], DType::BF16, &device)?;
        let offset_a =
            cuda_tensor(&[0., 1., 1. / 256.], &[1, 3], DType::BF16, &device)?.narrow(1, 1, 2)?;
        assert!(offset_a.is_contiguous());
        assert_eq!(offset_a.layout().start_offset(), 1);
        let b = cuda_tensor(&[192.], &[1, 1], DType::BF16, &device)?;

        let mut aligned = LoraExecution::new(registry.runtime_id(), vec![Some(0)]);
        aligned.insert(&site, 0, LoraWeights::new(aligned_a, b.clone(), 1.0)?)?;
        let mut offset = LoraExecution::new(registry.runtime_id(), vec![Some(0)]);
        offset.insert(&site, 0, LoraWeights::new(offset_a, b, 1.0)?)?;

        let fast = add_delta_cuda(&aligned, &site, &input, &base)?;
        assert!(try_add_delta_cuda(&offset, &site, &input, &base.copy()?)?.is_none());
        let fallback = super::super::reference::add_delta(&offset, &site, &input, base)?;
        let fast = fast.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        let fallback = fallback.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        assert_eq!(fast, fallback);
        assert_eq!(fast, vec![vec![192.]]);
        Ok(())
    }
}
