use std::{ops::Range, sync::Arc};

use candle_core::{cuda::cudarc::driver::sys, DType, Device, Result, Tensor};

use super::{
    current_lora_execution,
    reference::{add_delta, add_delta_reference},
    with_lora_execution, with_lora_execution_repeated_row, with_lora_execution_row_range,
    LoraAdapterWeights, LoraExecution, LoraExecutionArena, LoraLayerRegistry, LoraLinearSpec,
    LoraSiteHandle, LoraSiteKey, LoraSlotId, LoraWeights, LORA_BASE_SLOT,
};

const INPUT: usize = 16;
const OUTPUT: usize = 12;
const LOW_RANK: usize = 2;
// One table rank within a warp of expand lanes and one past it.
const HIGH_RANKS: [usize; 2] = [24, 40];
const LOW_RANK_SLOT: LoraSlotId = 0;
const HIGH_RANK_SLOT: LoraSlotId = 1;
// Resident, but targets only the other site.
const OTHER_SITE_SLOT: LoraSlotId = 2;
const SLOT_CAPACITY: usize = 4;
const STAGED_ROWS: usize = 6;
const CAPTURED_SLOTS: [LoraSlotId; STAGED_ROWS] = [
    HIGH_RANK_SLOT,
    LORA_BASE_SLOT,
    LOW_RANK_SLOT,
    OTHER_SITE_SLOT,
    HIGH_RANK_SLOT,
    LORA_BASE_SLOT,
];
const REPLAYED_SLOTS: [[LoraSlotId; STAGED_ROWS]; 2] = [
    [
        LORA_BASE_SLOT,
        LOW_RANK_SLOT,
        HIGH_RANK_SLOT,
        HIGH_RANK_SLOT,
        OTHER_SITE_SLOT,
        LOW_RANK_SLOT,
    ],
    [LORA_BASE_SLOT; STAGED_ROWS],
];

#[derive(Clone)]
enum Remap {
    None,
    Range(Range<usize>),
    Repeat { row: usize, rows: usize },
}

impl Remap {
    fn slots(&self, staged: &[LoraSlotId]) -> Vec<LoraSlotId> {
        match self {
            Self::None => staged.to_vec(),
            Self::Range(range) => staged[range.clone()].to_vec(),
            Self::Repeat { row, rows } => vec![staged[*row]; *rows],
        }
    }

    fn scope<T>(&self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        match self {
            Self::None => f(),
            Self::Range(range) => with_lora_execution_row_range(range.clone(), f),
            Self::Repeat { row, rows } => with_lora_execution_repeated_row(*row, *rows, f),
        }
    }
}

fn ramp(len: usize, period: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|index| ((index % period) as f32 - (period / 2) as f32) * scale)
        .collect()
}

fn tensor(data: Vec<f32>, shape: (usize, usize), dtype: DType, device: &Device) -> Result<Tensor> {
    Tensor::from_vec(data, shape, device)?.to_dtype(dtype)
}

fn weights(rank: usize, scale: f64, dtype: DType, device: &Device) -> Result<LoraWeights> {
    LoraWeights::new(
        tensor(ramp(rank * INPUT, 7, 0.125), (rank, INPUT), dtype, device)?,
        tensor(ramp(OUTPUT * rank, 5, 0.25), (OUTPUT, rank), dtype, device)?,
        scale,
    )
}

struct Fixture {
    registry: LoraLayerRegistry,
    site: Arc<LoraSiteHandle>,
    arena: Arc<LoraExecutionArena>,
}

fn fixture(dtype: DType, high_rank: usize, device: &Device) -> Result<Fixture> {
    let registry = LoraLayerRegistry::new();
    let register = |name: &str| {
        registry.register(
            LoraSiteKey::new(name),
            LoraLinearSpec::replicated(INPUT, OUTPUT),
            dtype,
            device.clone(),
        )
    };
    let site = register("proj")?;
    let other_site = register("other")?;
    registry.finalize()?;
    let arena = Arc::new(LoraExecutionArena::with_slot_capacity(SLOT_CAPACITY));
    for (slot, target, rank, scale) in [
        (LOW_RANK_SLOT, &site, LOW_RANK, 1.0),
        (HIGH_RANK_SLOT, &site, high_rank, 0.5),
        (OTHER_SITE_SLOT, &other_site, LOW_RANK, 1.0),
    ] {
        arena.install_adapter(
            slot,
            Arc::new(LoraAdapterWeights::new(
                registry.runtime_id(),
                vec![(target.clone(), weights(rank, scale, dtype, device)?)],
            )?),
        )?;
    }
    Ok(Fixture {
        registry,
        site,
        arena,
    })
}

fn tolerance(dtype: DType) -> f32 {
    match dtype {
        DType::BF16 => 0.03,
        DType::F16 => 0.01,
        _ => 1e-4,
    }
}

fn assert_close(fast: &Tensor, reference: &Tensor, tolerance: f32) -> Result<()> {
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

// Captures one site forward reading staged row slots, then replays it after restaging other slots.
fn check_replay(dtype: DType, high_rank: usize, remap: Remap, device: &Device) -> Result<()> {
    let Fixture {
        registry,
        site,
        arena,
    } = fixture(dtype, high_rank, device)?;
    let runtime_id = registry.runtime_id();
    let rows = remap.slots(&CAPTURED_SLOTS).len();
    let input = tensor(ramp(rows * INPUT, 9, 0.5), (rows, INPUT), dtype, device)?;
    let base = tensor(ramp(rows * OUTPUT, 4, 0.5), (rows, OUTPUT), dtype, device)?;
    let staged = Tensor::from_slice(&CAPTURED_SLOTS, STAGED_ROWS, device)?;
    let execution = Arc::new(
        LoraExecution::from_row_slots(runtime_id, CAPTURED_SLOTS.into(), arena.clone())
            .with_staged_row_slots([(device.location(), staged.clone())]),
    );
    let forward = || {
        with_lora_execution(Some(execution.clone()), || {
            remap.scope(|| {
                let current = current_lora_execution(runtime_id).expect("scoped execution");
                add_delta(&current, &site, &input, base.copy()?)
            })
        })
    };
    let reference = |staged_slots: &[LoraSlotId]| {
        let slots = remap
            .slots(staged_slots)
            .into_iter()
            .map(|slot| (slot != LORA_BASE_SLOT).then_some(slot))
            .collect();
        let execution = LoraExecution::new_with_arena(runtime_id, slots, arena.clone());
        add_delta_reference(&execution, &site, &input, base.clone())
    };

    let cuda = device.as_cuda_device()?;
    // Strided copies upload their layout, which a capture may only read from what the warmup cached.
    let _htod_cache = cuda.enable_cuda_graph_htod_cache();
    assert_close(&forward()?, &reference(&CAPTURED_SLOTS)?, tolerance(dtype))?;
    device.synchronize()?;
    let stream = cuda.cuda_stream();
    let tracking = stream.context().is_event_tracking();
    if tracking {
        unsafe { stream.context().disable_event_tracking() };
    }
    let began = stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED);
    let captured = began.is_ok().then(&forward);
    let graph = stream.end_capture(
        sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
    );
    if tracking {
        unsafe { stream.context().enable_event_tracking() };
    }
    began.map_err(candle_core::Error::wrap)?;
    let captured = captured.expect("capture began")?;
    let graph = graph
        .map_err(candle_core::Error::wrap)?
        .expect("captured LoRA graph");

    for staged_slots in REPLAYED_SLOTS {
        staged.slice_set(
            &Tensor::from_slice(&staged_slots, STAGED_ROWS, device)?,
            0,
            0,
        )?;
        device.synchronize()?;
        graph.launch().map_err(candle_core::Error::wrap)?;
        device.synchronize()?;
        assert_close(&captured, &reference(&staged_slots)?, tolerance(dtype))?;
    }
    Ok(())
}

// A synchronize from another capture test invalidates a stream capture, so they take turns.
static CAPTURE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn check_all_dtypes(remap: Remap) -> Result<()> {
    let _serial = CAPTURE_LOCK.lock().unwrap();
    let device = Device::new_cuda_with_stream(0)?;
    for dtype in [DType::F16, DType::BF16, DType::F32] {
        for high_rank in HIGH_RANKS {
            check_replay(dtype, high_rank, remap.clone(), &device)?;
        }
    }
    Ok(())
}

#[test]
fn captured_linear_replays_restaged_slots() -> Result<()> {
    check_all_dtypes(Remap::None)
}

#[test]
fn captured_row_range_replays_restaged_slots() -> Result<()> {
    check_all_dtypes(Remap::Range(1..5))
}

#[test]
fn captured_repeated_row_replays_restaged_slots() -> Result<()> {
    for row in [0, 2] {
        check_all_dtypes(Remap::Repeat { row, rows: 5 })?;
    }
    Ok(())
}
