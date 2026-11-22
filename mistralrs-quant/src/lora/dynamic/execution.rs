use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap, HashSet},
    ops::Range,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex, OnceLock,
    },
};

use candle_core::{Device, DeviceLocation, Result, Tensor};

use super::{
    DynamicLoraWeights, LoraExpertSiteHandle, LoraExpertWeights, LoraRuntimeId, LoraSiteHandle,
};

pub type LoraSlotId = u32;

/// Row slot of a token that runs the base model only.
pub const LORA_BASE_SLOT: LoraSlotId = u32::MAX;

const LORA_ROW_SLOT_BUFFER_CAPACITY: usize = 32;

static NEXT_LORA_EPOCH: AtomicU64 = AtomicU64::new(1);
#[cfg(feature = "cuda")]
static NEXT_LORA_EXECUTION_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum LoraRowRemap {
    Range { start: usize, end: usize },
    Repeat { row: usize, rows: usize },
}

fn next_lora_epoch() -> u64 {
    NEXT_LORA_EPOCH.fetch_add(1, Ordering::Relaxed)
}

struct SharedRowSlots {
    host: Arc<[LoraSlotId]>,
    device: Tensor,
}

pub struct LoraExecutionArena {
    slot_capacity: Option<usize>,
    resident: Mutex<Arc<LoraResidentSet>>,
    epoch: AtomicU64,
    row_slots: Mutex<HashMap<(DeviceLocation, usize), SharedRowSlots>>,
    row_slot_uploads: AtomicU64,
    #[cfg(feature = "cuda")]
    expert_cuda: Mutex<super::expert_cuda::ExpertCudaCache>,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LoraExecutionArenaStats {
    pub cached_routing_resources: usize,
    pub cached_weight_tables: usize,
    pub weight_table_uploads: usize,
    pub row_slot_uploads: usize,
    pub metadata_builds: usize,
}

impl std::fmt::Debug for LoraExecutionArena {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("LoraExecutionArena")
    }
}

impl Default for LoraExecutionArena {
    fn default() -> Self {
        Self::new()
    }
}

type SlotUpdate<'a> =
    dyn FnOnce(Option<&Arc<LoraAdapterWeights>>) -> Result<Option<Arc<LoraAdapterWeights>>> + 'a;

impl LoraExecutionArena {
    /// An arena whose slot tables grow with the highest installed slot.
    pub fn new() -> Self {
        Self::with_capacity(None)
    }

    /// An arena whose slot tables always span `slot_capacity` adapters.
    pub fn with_slot_capacity(slot_capacity: usize) -> Self {
        Self::with_capacity(Some(slot_capacity))
    }

    fn with_capacity(slot_capacity: Option<usize>) -> Self {
        let resident = LoraResidentSet::new(Vec::new(), slot_capacity);
        Self {
            slot_capacity,
            epoch: AtomicU64::new(resident.epoch),
            resident: Mutex::new(Arc::new(resident)),
            row_slots: Mutex::new(HashMap::new()),
            row_slot_uploads: AtomicU64::new(0),
            #[cfg(feature = "cuda")]
            expert_cuda: Mutex::default(),
        }
    }

    pub fn resident(&self) -> Arc<LoraResidentSet> {
        self.resident
            .lock()
            .expect("LoRA resident set poisoned")
            .clone()
    }

    /// Changes whenever an adapter becomes resident or is released.
    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    fn replace_slot(&self, slot: LoraSlotId, update: Box<SlotUpdate<'_>>) -> Result<()> {
        let index = slot as usize;
        if let Some(capacity) = self.slot_capacity {
            if index >= capacity {
                candle_core::bail!(
                    "LoRA slot {slot} exceeds the resident capacity of {capacity} adapters"
                );
            }
        }
        let mut resident = self.resident.lock().expect("LoRA resident set poisoned");
        let mut slots = resident.slots.clone();
        let adapter = update(slots.get(index).and_then(Option::as_ref))?;
        if slots.len() <= index {
            slots.resize(index + 1, None);
        }
        slots[index] = adapter;
        while slots.last().is_some_and(Option::is_none) {
            slots.pop();
        }
        let next = LoraResidentSet::new(slots, self.slot_capacity);
        self.epoch.store(next.epoch, Ordering::Release);
        *resident = Arc::new(next);
        Ok(())
    }

    /// Makes `weights` resident in `slot`, replacing an adapter that is being released.
    pub fn install_adapter(
        &self,
        slot: LoraSlotId,
        weights: Arc<LoraAdapterWeights>,
    ) -> Result<()> {
        self.replace_slot(slot, Box::new(|_| Ok(Some(weights))))
    }

    /// Frees `slot` if `weights` still occupies it.
    pub fn release_adapter(&self, slot: LoraSlotId, weights: &Arc<LoraAdapterWeights>) {
        if self
            .resident()
            .adapter(slot)
            .is_some_and(|installed| Arc::ptr_eq(installed, weights))
        {
            self.replace_slot(
                slot,
                Box::new(|installed| {
                    Ok(installed
                        .filter(|installed| !Arc::ptr_eq(installed, weights))
                        .cloned())
                }),
            )
            .expect("resident LoRA slot is within capacity");
        }
    }

    fn assemble_slot(
        &self,
        runtime_id: LoraRuntimeId,
        slot: LoraSlotId,
        update: impl FnOnce(&mut LoraAdapterWeights) -> Result<()>,
    ) -> Result<()> {
        self.replace_slot(
            slot,
            Box::new(|installed| {
                let mut adapter = match installed {
                    Some(installed) if installed.assembled => installed.as_ref().clone(),
                    Some(_) => {
                        candle_core::bail!("LoRA adapter weights were already installed for slot")
                    }
                    None => LoraAdapterWeights::assembled(runtime_id),
                };
                update(&mut adapter)?;
                Ok(Some(Arc::new(adapter)))
            }),
        )
    }

    fn shared_row_slots(&self, host: &Arc<[LoraSlotId]>, device: &Device) -> Result<Tensor> {
        let key = (device.location(), host.len());
        let mut buffers = self.row_slots.lock().expect("LoRA row slot cache poisoned");
        if let Some(buffer) = buffers.get(&key) {
            if buffer.host == *host {
                return Ok(buffer.device.clone());
            }
        }
        if buffers.len() >= LORA_ROW_SLOT_BUFFER_CAPACITY && !buffers.contains_key(&key) {
            buffers.clear();
        }
        let tensor = Tensor::from_slice(host, host.len(), device)?;
        self.row_slot_uploads.fetch_add(1, Ordering::Relaxed);
        buffers.insert(
            key,
            SharedRowSlots {
                host: host.clone(),
                device: tensor.clone(),
            },
        );
        Ok(tensor)
    }

    #[cfg(feature = "cuda")]
    pub fn cached_expert_cuda_resources(&self) -> usize {
        self.expert_cuda
            .lock()
            .expect("expert LoRA CUDA arena poisoned")
            .len()
    }

    #[cfg(feature = "cuda")]
    pub fn cuda_stats(&self) -> LoraExecutionArenaStats {
        let (routing, metadata) = self
            .expert_cuda
            .lock()
            .expect("expert LoRA CUDA arena poisoned")
            .stats();
        let (tables, uploads) = self.resident().cuda_tables().stats();
        LoraExecutionArenaStats {
            cached_routing_resources: routing,
            cached_weight_tables: tables,
            weight_table_uploads: uploads,
            row_slot_uploads: usize::try_from(self.row_slot_uploads.load(Ordering::Relaxed))
                .unwrap_or(usize::MAX),
            metadata_builds: metadata,
        }
    }
}

#[derive(Clone, Debug)]
pub struct LoraWeights {
    pub(crate) a: Tensor,
    pub(crate) b: Tensor,
    pub(crate) scale: f64,
}

impl LoraWeights {
    pub fn new(a: Tensor, b: Tensor, scale: f64) -> Result<Self> {
        let (rank, _) = a.dims2()?;
        let (_, b_rank) = b.dims2()?;
        if rank == 0 {
            candle_core::bail!("LoRA rank must be nonzero");
        }
        if rank != b_rank {
            candle_core::bail!("LoRA A rank {rank} does not match B rank {b_rank}");
        }
        if a.dtype() != b.dtype() {
            candle_core::bail!(
                "LoRA A dtype {:?} does not match B dtype {:?}",
                a.dtype(),
                b.dtype()
            );
        }
        if a.device().location() != b.device().location() {
            candle_core::bail!("LoRA A and B must be on the same device");
        }
        if !scale.is_finite() {
            candle_core::bail!("LoRA scale must be finite");
        }
        Ok(Self { a, b, scale })
    }

    pub fn a(&self) -> &Tensor {
        &self.a
    }

    pub fn b(&self) -> &Tensor {
        &self.b
    }

    pub fn scale(&self) -> f64 {
        self.scale
    }
}

#[derive(Clone, Debug)]
pub struct LoraAdapterWeights {
    runtime_id: LoraRuntimeId,
    weights: HashMap<u32, Arc<LoraWeights>>,
    expert_weights: HashMap<u32, Arc<LoraExpertWeights>>,
    assembled: bool,
}

impl LoraAdapterWeights {
    pub fn new(runtime_id: LoraRuntimeId, weights: impl Into<DynamicLoraWeights>) -> Result<Self> {
        let weights = weights.into();
        let mut by_site = HashMap::with_capacity(weights.linear.len());
        for (site, weights) in weights.linear {
            if site.runtime_id() != runtime_id {
                candle_core::bail!("LoRA weights belong to a different runtime");
            }
            let site_id = site.id()?;
            if by_site.insert(site_id, Arc::new(weights)).is_some() {
                candle_core::bail!("LoRA weights contain a duplicate site");
            }
        }
        let mut experts_by_site = HashMap::with_capacity(weights.experts.len());
        for (site, weights) in weights.experts {
            if site.runtime_id() != runtime_id {
                candle_core::bail!("expert LoRA weights belong to a different runtime");
            }
            weights.validate_for_site(&site)?;
            let site_id = site.id()?;
            if experts_by_site.insert(site_id, Arc::new(weights)).is_some() {
                candle_core::bail!("expert LoRA weights contain a duplicate site");
            }
        }
        Ok(Self {
            runtime_id,
            weights: by_site,
            expert_weights: experts_by_site,
            assembled: false,
        })
    }

    fn assembled(runtime_id: LoraRuntimeId) -> Self {
        Self {
            runtime_id,
            weights: HashMap::new(),
            expert_weights: HashMap::new(),
            assembled: true,
        }
    }

    pub(super) fn weights(&self, site_id: u32) -> Option<&Arc<LoraWeights>> {
        self.weights.get(&site_id)
    }

    pub(super) fn expert_weights(&self, site_id: u32) -> Option<&Arc<LoraExpertWeights>> {
        self.expert_weights.get(&site_id)
    }
}

/// The adapters resident at one epoch by slot; immutable, so holders keep its table tensors alive.
pub struct LoraResidentSet {
    epoch: u64,
    capacity: usize,
    slots: Vec<Option<Arc<LoraAdapterWeights>>>,
    linear_sites: HashSet<u32>,
    expert_sites: HashSet<u32>,
    #[cfg(feature = "cuda")]
    cuda_tables: super::slot_table::ResidentCudaTables,
}

impl std::fmt::Debug for LoraResidentSet {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("LoraResidentSet")
            .field("epoch", &self.epoch)
            .field("capacity", &self.capacity)
            .finish_non_exhaustive()
    }
}

impl LoraResidentSet {
    fn new(slots: Vec<Option<Arc<LoraAdapterWeights>>>, slot_capacity: Option<usize>) -> Self {
        let linear_sites = slots
            .iter()
            .flatten()
            .flat_map(|adapter| adapter.weights.keys().copied())
            .collect();
        let expert_sites = slots
            .iter()
            .flatten()
            .flat_map(|adapter| adapter.expert_weights.keys().copied())
            .collect();
        Self {
            epoch: next_lora_epoch(),
            capacity: slot_capacity.unwrap_or(slots.len()).max(1),
            slots,
            linear_sites,
            expert_sites,
            #[cfg(feature = "cuda")]
            cuda_tables: Default::default(),
        }
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Entries in every slot table built from this set.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn adapter(&self, slot: LoraSlotId) -> Option<&Arc<LoraAdapterWeights>> {
        self.slots.get(slot as usize)?.as_ref()
    }

    pub(super) fn weights(&self, site_id: u32, slot: LoraSlotId) -> Option<&Arc<LoraWeights>> {
        self.adapter(slot)?.weights(site_id)
    }

    pub(super) fn expert_weights(
        &self,
        site_id: u32,
        slot: LoraSlotId,
    ) -> Option<&Arc<LoraExpertWeights>> {
        self.adapter(slot)?.expert_weights(site_id)
    }

    #[cfg(feature = "cuda")]
    pub(super) fn cuda_tables(&self) -> &super::slot_table::ResidentCudaTables {
        &self.cuda_tables
    }
}

pub struct LoraExecution {
    #[cfg(feature = "cuda")]
    execution_id: u64,
    runtime_id: LoraRuntimeId,
    row_slots: Arc<[LoraSlotId]>,
    resident: Arc<LoraResidentSet>,
    rows_by_slot: OnceLock<BTreeMap<LoraSlotId, Arc<[usize]>>>,
    row_indices: Mutex<HashMap<(DeviceLocation, LoraSlotId), Tensor>>,
    device_row_slots: Mutex<HashMap<DeviceLocation, Tensor>>,
    staged_row_slots: bool,
    row_remaps: Mutex<HashMap<LoraRowRemap, Arc<LoraExecution>>>,
    #[cfg(feature = "cuda")]
    retained: Mutex<Vec<Arc<dyn std::any::Any + Send + Sync>>>,
    arena: Arc<LoraExecutionArena>,
}

impl std::fmt::Debug for LoraExecution {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("LoraExecution")
            .field("runtime_id", &self.runtime_id)
            .field("row_slots", &self.row_slots)
            .field("resident", &self.resident)
            .field("staged_row_slots", &self.staged_row_slots)
            .finish_non_exhaustive()
    }
}

fn sentinel_slots(slots: impl IntoIterator<Item = Option<LoraSlotId>>) -> Arc<[LoraSlotId]> {
    slots
        .into_iter()
        .map(|slot| slot.unwrap_or(LORA_BASE_SLOT))
        .collect()
}

impl LoraExecution {
    fn site_id(&self, site: &LoraSiteHandle) -> Result<u32> {
        if site.runtime_id() != self.runtime_id {
            candle_core::bail!("LoRA site and execution belong to different runtimes");
        }
        site.id()
    }

    fn expert_site_id(&self, site: &LoraExpertSiteHandle) -> Result<u32> {
        if site.runtime_id() != self.runtime_id {
            candle_core::bail!("expert LoRA site and execution belong to different runtimes");
        }
        site.id()
    }

    pub fn new(runtime_id: LoraRuntimeId, row_slots: Vec<Option<LoraSlotId>>) -> Self {
        Self::new_with_arena(runtime_id, row_slots, Arc::new(LoraExecutionArena::new()))
    }

    pub fn new_with_arena(
        runtime_id: LoraRuntimeId,
        row_slots: Vec<Option<LoraSlotId>>,
        arena: Arc<LoraExecutionArena>,
    ) -> Self {
        Self::from_row_slots(runtime_id, sentinel_slots(row_slots), arena)
    }

    /// `row_slots` holds one resident slot per row, or `LORA_BASE_SLOT`.
    pub fn from_row_slots(
        runtime_id: LoraRuntimeId,
        row_slots: Arc<[LoraSlotId]>,
        arena: Arc<LoraExecutionArena>,
    ) -> Self {
        Self {
            #[cfg(feature = "cuda")]
            execution_id: NEXT_LORA_EXECUTION_ID.fetch_add(1, Ordering::Relaxed),
            runtime_id,
            row_slots,
            resident: arena.resident(),
            rows_by_slot: OnceLock::new(),
            row_indices: Mutex::new(HashMap::new()),
            device_row_slots: Mutex::new(HashMap::new()),
            staged_row_slots: false,
            row_remaps: Mutex::new(HashMap::new()),
            #[cfg(feature = "cuda")]
            retained: Mutex::new(Vec::new()),
            arena,
        }
    }

    pub fn from_sequence_slots(
        runtime_id: LoraRuntimeId,
        sequence_slots: &[Option<LoraSlotId>],
        sequence_length: usize,
    ) -> Self {
        Self::from_sequence_slots_with_arena(
            runtime_id,
            sequence_slots,
            sequence_length,
            Arc::new(LoraExecutionArena::new()),
        )
    }

    pub fn from_sequence_slots_with_arena(
        runtime_id: LoraRuntimeId,
        sequence_slots: &[Option<LoraSlotId>],
        sequence_length: usize,
        arena: Arc<LoraExecutionArena>,
    ) -> Self {
        let row_slots = sequence_slots
            .iter()
            .flat_map(|slot| std::iter::repeat_n(*slot, sequence_length));
        Self::from_row_slots(runtime_id, sentinel_slots(row_slots), arena)
    }

    pub fn from_ragged_sequence_slots_with_arena(
        runtime_id: LoraRuntimeId,
        sequence_slots: &[Option<LoraSlotId>],
        sequence_lengths: &[usize],
        arena: Arc<LoraExecutionArena>,
    ) -> Self {
        assert_eq!(sequence_slots.len(), sequence_lengths.len());
        let row_slots = sequence_slots
            .iter()
            .zip(sequence_lengths)
            .flat_map(|(slot, &length)| std::iter::repeat_n(*slot, length));
        Self::from_row_slots(runtime_id, sentinel_slots(row_slots), arena)
    }

    /// Reads row slots only from `buffers`, which the caller rewrites before each graph replay.
    pub fn with_staged_row_slots(
        mut self,
        buffers: impl IntoIterator<Item = (DeviceLocation, Tensor)>,
    ) -> Self {
        self.device_row_slots = Mutex::new(buffers.into_iter().collect());
        self.staged_row_slots = true;
        self
    }

    pub fn runtime_id(&self) -> LoraRuntimeId {
        self.runtime_id
    }

    #[cfg(feature = "cuda")]
    pub(super) fn execution_id(&self) -> u64 {
        self.execution_id
    }

    pub fn arena(&self) -> &Arc<LoraExecutionArena> {
        &self.arena
    }

    pub fn resident(&self) -> &Arc<LoraResidentSet> {
        &self.resident
    }

    pub fn row_slots(&self) -> &[LoraSlotId] {
        &self.row_slots
    }

    pub fn has_adapter_rows(&self) -> bool {
        self.row_slots.iter().any(|slot| *slot != LORA_BASE_SLOT)
    }

    // A repeated staged row is a device copy, redone on every scope entry so a capture records it.
    fn restage_repeated_row(&self, source: &Self, row: usize) -> Result<()> {
        let source = source
            .device_row_slots
            .lock()
            .expect("LoRA row slot buffers poisoned");
        let mut repeated = self
            .device_row_slots
            .lock()
            .expect("LoRA row slot buffers poisoned");
        let rows = self.row_slots.len();
        for (location, buffer) in source.iter() {
            let slots = buffer.narrow(0, row, 1)?.broadcast_as(rows)?.contiguous()?;
            match repeated.get(location) {
                Some(target) => target.slice_set(&slots, 0, 0)?,
                None => {
                    repeated.insert(*location, slots);
                }
            }
        }
        Ok(())
    }

    fn remap_rows(&self, remap: LoraRowRemap) -> Result<Arc<Self>> {
        let execution = self.cached_remap(remap)?;
        if let (true, LoraRowRemap::Repeat { row, rows }) = (self.staged_row_slots, remap) {
            if rows != 0 {
                execution.restage_repeated_row(self, row)?;
            }
        }
        Ok(execution)
    }

    fn cached_remap(&self, remap: LoraRowRemap) -> Result<Arc<Self>> {
        if let Some(execution) = self
            .row_remaps
            .lock()
            .expect("LoRA row remap cache poisoned")
            .get(&remap)
        {
            return Ok(execution.clone());
        }
        let row_slots: Arc<[LoraSlotId]> = match remap {
            LoraRowRemap::Range { start, end } => {
                if start > end {
                    candle_core::bail!("LoRA route row range is reversed");
                }
                self.row_slots
                    .get(start..end)
                    .ok_or_else(|| {
                        candle_core::Error::msg(format!(
                            "LoRA route row range {start}..{end} exceeds {} rows",
                            self.row_slots.len()
                        ))
                    })?
                    .into()
            }
            LoraRowRemap::Repeat { row, rows } => {
                let slot = self.row_slots.get(row).copied().ok_or_else(|| {
                    candle_core::Error::msg(format!(
                        "LoRA route row {row} is outside {} rows",
                        self.row_slots.len()
                    ))
                })?;
                vec![slot; rows].into()
            }
        };
        let mut execution = Self::from_row_slots(self.runtime_id, row_slots, self.arena.clone());
        execution.resident = self.resident.clone();
        execution.staged_row_slots = self.staged_row_slots;
        if let (true, LoraRowRemap::Range { start, end }) = (self.staged_row_slots, remap) {
            let staged = self
                .device_row_slots
                .lock()
                .expect("LoRA row slot buffers poisoned");
            let narrowed = staged
                .iter()
                .map(|(location, buffer)| Ok((*location, buffer.narrow(0, start, end - start)?)))
                .collect::<Result<_>>()?;
            execution.device_row_slots = Mutex::new(narrowed);
        }
        let execution = Arc::new(execution);
        let mut cache = self
            .row_remaps
            .lock()
            .expect("LoRA row remap cache poisoned");
        Ok(cache.entry(remap).or_insert(execution).clone())
    }

    pub(crate) fn rows_by_slot(&self) -> &BTreeMap<LoraSlotId, Arc<[usize]>> {
        self.rows_by_slot.get_or_init(|| {
            let mut rows_by_slot = BTreeMap::<LoraSlotId, Vec<usize>>::new();
            for (row, slot) in self.row_slots.iter().enumerate() {
                if *slot != LORA_BASE_SLOT {
                    rows_by_slot.entry(*slot).or_default().push(row);
                }
            }
            rows_by_slot
                .into_iter()
                .map(|(slot, rows)| (slot, rows.into()))
                .collect()
        })
    }

    #[cfg(feature = "cuda")]
    pub(super) fn expert_cuda_cache(
        &self,
    ) -> std::sync::MutexGuard<'_, super::expert_cuda::ExpertCudaCache> {
        self.arena
            .expert_cuda
            .lock()
            .expect("expert LoRA CUDA arena poisoned")
    }

    /// Keeps device state a captured launch points at alive for as long as this execution.
    #[cfg(feature = "cuda")]
    pub(super) fn retain(&self, resource: Arc<dyn std::any::Any + Send + Sync>) {
        let mut retained = self.retained.lock().expect("LoRA retained set poisoned");
        if !retained.iter().any(|known| Arc::ptr_eq(known, &resource)) {
            retained.push(resource);
        }
    }

    pub(crate) fn row_indices(&self, slot: LoraSlotId, device: &Device) -> Result<Option<Tensor>> {
        let Some(rows) = self.rows_by_slot().get(&slot) else {
            return Ok(None);
        };
        let key = (device.location(), slot);
        let mut cache = self
            .row_indices
            .lock()
            .expect("LoRA row index cache poisoned");
        if let Some(indices) = cache.get(&key) {
            return Ok(Some(indices.clone()));
        }
        bail_if_capturing(device, "LoRA row indices")?;
        let rows = rows
            .iter()
            .map(|row| u32::try_from(*row).map_err(candle_core::Error::wrap))
            .collect::<Result<Vec<_>>>()?;
        let row_count = rows.len();
        let indices = Tensor::from_vec(rows, row_count, device)?;
        cache.insert(key, indices.clone());
        Ok(Some(indices))
    }

    /// The row slots as a `u32` tensor on `device`.
    pub fn device_row_slots(&self, device: &Device) -> Result<Tensor> {
        let mut buffers = self
            .device_row_slots
            .lock()
            .expect("LoRA row slot buffers poisoned");
        if let Some(buffer) = buffers.get(&device.location()) {
            return Ok(buffer.clone());
        }
        if self.staged_row_slots {
            candle_core::bail!(
                "LoRA row slots were not staged on {:?} for {} rows",
                device.location(),
                self.row_slots.len()
            );
        }
        bail_if_capturing(device, "LoRA row slots")?;
        let buffer = self.arena.shared_row_slots(&self.row_slots, device)?;
        buffers.insert(device.location(), buffer.clone());
        Ok(buffer)
    }

    fn refresh_resident(&mut self) {
        self.resident = self.arena.resident();
        self.row_remaps
            .get_mut()
            .expect("LoRA row remap cache poisoned")
            .clear();
    }

    pub fn insert(
        &mut self,
        site: &LoraSiteHandle,
        slot: LoraSlotId,
        weights: LoraWeights,
    ) -> Result<()> {
        self.insert_shared(site, slot, Arc::new(weights))
    }

    pub fn insert_shared(
        &mut self,
        site: &LoraSiteHandle,
        slot: LoraSlotId,
        weights: Arc<LoraWeights>,
    ) -> Result<()> {
        let site_id = self.site_id(site)?;
        let installed = self.arena.resident();
        if !installed
            .weights(site_id, slot)
            .is_some_and(|installed| Arc::ptr_eq(installed, &weights))
        {
            self.arena.assemble_slot(self.runtime_id, slot, |adapter| {
                if adapter.weights.contains_key(&site_id) {
                    candle_core::bail!("LoRA weights were already installed for site and slot");
                }
                adapter.weights.insert(site_id, weights);
                Ok(())
            })?;
        }
        self.refresh_resident();
        Ok(())
    }

    pub fn insert_adapter(
        &mut self,
        slot: LoraSlotId,
        weights: Arc<LoraAdapterWeights>,
    ) -> Result<()> {
        if weights.runtime_id != self.runtime_id {
            candle_core::bail!("LoRA adapter weights belong to a different runtime");
        }
        match self.arena.resident().adapter(slot) {
            Some(installed) if Arc::ptr_eq(installed, &weights) => {}
            Some(_) => candle_core::bail!("LoRA adapter slot was already installed"),
            None => self.arena.install_adapter(slot, weights)?,
        }
        self.refresh_resident();
        Ok(())
    }

    pub fn weights(
        &self,
        site: &LoraSiteHandle,
        slot: LoraSlotId,
    ) -> Result<Option<&Arc<LoraWeights>>> {
        let site_id = self.site_id(site)?;
        Ok(self.resident.weights(site_id, slot))
    }

    pub fn insert_expert(
        &mut self,
        site: &LoraExpertSiteHandle,
        slot: LoraSlotId,
        weights: LoraExpertWeights,
    ) -> Result<()> {
        self.insert_expert_shared(site, slot, Arc::new(weights))
    }

    pub fn insert_expert_shared(
        &mut self,
        site: &LoraExpertSiteHandle,
        slot: LoraSlotId,
        weights: Arc<LoraExpertWeights>,
    ) -> Result<()> {
        let site_id = self.expert_site_id(site)?;
        weights.validate_for_site(site)?;
        let installed = self.arena.resident();
        if !installed
            .expert_weights(site_id, slot)
            .is_some_and(|installed| Arc::ptr_eq(installed, &weights))
        {
            self.arena.assemble_slot(self.runtime_id, slot, |adapter| {
                if adapter.expert_weights.contains_key(&site_id) {
                    candle_core::bail!(
                        "expert LoRA weights were already installed for site and slot"
                    );
                }
                adapter.expert_weights.insert(site_id, weights);
                Ok(())
            })?;
        }
        self.refresh_resident();
        Ok(())
    }

    pub fn expert_weights(
        &self,
        site: &LoraExpertSiteHandle,
        slot: LoraSlotId,
    ) -> Result<Option<&Arc<LoraExpertWeights>>> {
        let site_id = self.expert_site_id(site)?;
        Ok(self.resident.expert_weights(site_id, slot))
    }

    /// Whether any resident adapter targets `site`, whichever rows this step routes.
    pub fn site_is_active(&self, site: &LoraSiteHandle) -> Result<bool> {
        let site_id = self.site_id(site)?;
        Ok(self.resident.linear_sites.contains(&site_id))
    }

    /// Whether a row selects an adapter targeting `site`; staged rows count every resident adapter.
    pub fn site_is_routed(&self, site: &LoraSiteHandle) -> Result<bool> {
        let site_id = self.site_id(site)?;
        let targeted = self.resident.linear_sites.contains(&site_id);
        if self.staged_row_slots || !targeted {
            return Ok(targeted);
        }
        Ok(self
            .rows_by_slot()
            .keys()
            .any(|slot| self.resident.weights(site_id, *slot).is_some()))
    }

    pub fn expert_site_is_active(&self, site: &LoraExpertSiteHandle) -> Result<bool> {
        let site_id = self.expert_site_id(site)?;
        Ok(self.resident.expert_sites.contains(&site_id))
    }
}

// A host upload inside a capture would be baked into the graph as a constant.
pub(super) fn bail_if_capturing(device: &Device, what: &str) -> Result<()> {
    #[cfg(feature = "cuda")]
    if let Device::Cuda(device) = device {
        if crate::cuda_memory::stream_capturing(device) {
            candle_core::bail!("{what} cannot be uploaded while capturing a CUDA graph");
        }
    }
    #[cfg(not(feature = "cuda"))]
    let _ = (device, what);
    Ok(())
}

thread_local! {
    static LORA_EXECUTIONS: RefCell<Vec<Arc<LoraExecution>>> = const { RefCell::new(Vec::new()) };
}

struct ExecutionGuard {
    count: usize,
}

impl Drop for ExecutionGuard {
    fn drop(&mut self) {
        LORA_EXECUTIONS.with(|executions| {
            let mut executions = executions.borrow_mut();
            let retained = executions
                .len()
                .checked_sub(self.count)
                .expect("LoRA execution scope stack underflow");
            executions.truncate(retained);
        });
    }
}

pub fn with_lora_execution<T>(execution: Option<Arc<LoraExecution>>, f: impl FnOnce() -> T) -> T {
    let Some(execution) = execution else {
        return f();
    };
    LORA_EXECUTIONS.with(|executions| executions.borrow_mut().push(execution));
    let _guard = ExecutionGuard { count: 1 };
    f()
}

struct SuspendedExecutions {
    executions: Vec<Arc<LoraExecution>>,
}

impl Drop for SuspendedExecutions {
    fn drop(&mut self) {
        LORA_EXECUTIONS.with(|executions| {
            *executions.borrow_mut() = std::mem::take(&mut self.executions);
        });
    }
}

/// Runs `f` with no execution in scope, for a network that shares layers with the adapted model.
pub fn without_lora_execution<T>(f: impl FnOnce() -> T) -> T {
    let executions =
        LORA_EXECUTIONS.with(|executions| std::mem::take(&mut *executions.borrow_mut()));
    let _guard = SuspendedExecutions { executions };
    f()
}

fn with_remapped_lora_execution<T>(
    remap: LoraRowRemap,
    f: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let scoped = LORA_EXECUTIONS.with(|executions| {
        executions
            .borrow()
            .iter()
            .map(|execution| execution.remap_rows(remap))
            .collect::<Result<Vec<_>>>()
    })?;
    if scoped.is_empty() {
        return f();
    }
    let count = scoped.len();
    LORA_EXECUTIONS.with(|executions| executions.borrow_mut().extend(scoped));
    let _guard = ExecutionGuard { count };
    f()
}

pub fn with_lora_execution_row_range<T>(
    rows: Range<usize>,
    f: impl FnOnce() -> Result<T>,
) -> Result<T> {
    if rows.start > rows.end {
        candle_core::bail!("LoRA route row range is reversed");
    }
    with_remapped_lora_execution(
        LoraRowRemap::Range {
            start: rows.start,
            end: rows.end,
        },
        f,
    )
}

pub fn with_lora_execution_repeated_row<T>(
    row: usize,
    rows: usize,
    f: impl FnOnce() -> Result<T>,
) -> Result<T> {
    with_remapped_lora_execution(LoraRowRemap::Repeat { row, rows }, f)
}

pub(crate) fn current_lora_execution(runtime_id: LoraRuntimeId) -> Option<Arc<LoraExecution>> {
    LORA_EXECUTIONS.with(|executions| {
        executions
            .borrow()
            .iter()
            .rev()
            .find(|execution| execution.runtime_id == runtime_id)
            .cloned()
    })
}

pub fn has_active_lora_execution() -> bool {
    LORA_EXECUTIONS.with(|executions| !executions.borrow().is_empty())
}

#[cfg(test)]
mod tests {
    use std::{
        cell::Cell,
        panic::{catch_unwind, AssertUnwindSafe},
    };

    use super::*;

    fn optional_slots(row_slots: &[LoraSlotId]) -> Vec<Option<LoraSlotId>> {
        row_slots
            .iter()
            .map(|slot| (*slot != LORA_BASE_SLOT).then_some(*slot))
            .collect()
    }
    use crate::{
        DynamicLoraWeights, LoraExpertProjectionNames, LoraExpertProjectionWeights,
        LoraExpertSiteSpec, LoraLayerRegistry, Shard,
    };

    fn finalized_site() -> Result<(LoraLayerRegistry, Arc<LoraSiteHandle>)> {
        let registry = LoraLayerRegistry::new();
        let site = registry.register(
            crate::LoraSiteKey::new("proj"),
            crate::LoraLinearSpec::replicated(1, 1),
            candle_core::DType::F32,
            candle_core::Device::Cpu,
        )?;
        registry.finalize()?;
        Ok((registry, site))
    }

    #[test]
    fn ragged_sequence_slots_expand_in_packed_order() -> Result<()> {
        let (registry, _) = finalized_site()?;
        let execution = LoraExecution::from_ragged_sequence_slots_with_arena(
            registry.runtime_id(),
            &[Some(3), None, Some(7)],
            &[2, 1, 3],
            Arc::new(LoraExecutionArena::new()),
        );

        assert_eq!(
            optional_slots(execution.row_slots()),
            [Some(3), Some(3), None, Some(7), Some(7), Some(7)]
        );
        assert_eq!(execution.rows_by_slot()[&3].as_ref(), &[0, 1]);
        assert_eq!(execution.rows_by_slot()[&7].as_ref(), &[3, 4, 5]);
        Ok(())
    }

    fn scalar_weights(value: f32) -> Result<LoraWeights> {
        LoraWeights::new(
            Tensor::new(&[[value]], &candle_core::Device::Cpu)?,
            Tensor::new(&[[value]], &candle_core::Device::Cpu)?,
            1.0,
        )
    }

    fn adapter_weights(
        registry: &LoraLayerRegistry,
        site: Arc<LoraSiteHandle>,
        value: f32,
    ) -> Result<Arc<LoraAdapterWeights>> {
        Ok(Arc::new(LoraAdapterWeights::new(
            registry.runtime_id(),
            vec![(site, scalar_weights(value)?)],
        )?))
    }

    #[test]
    fn scopes_nest_and_restore() {
        let first_id = LoraLayerRegistry::new().runtime_id();
        let second_id = LoraLayerRegistry::new().runtime_id();
        let first = Arc::new(LoraExecution::new(first_id, vec![Some(1)]));
        let second = Arc::new(LoraExecution::new(second_id, vec![Some(2)]));

        assert!(!has_active_lora_execution());
        with_lora_execution(Some(first), || {
            assert!(has_active_lora_execution());
            assert!(current_lora_execution(first_id).is_some());
            with_lora_execution(Some(second), || {
                assert!(has_active_lora_execution());
                assert!(current_lora_execution(first_id).is_some());
                assert!(current_lora_execution(second_id).is_some());
            });
            assert!(has_active_lora_execution());
            assert!(current_lora_execution(first_id).is_some());
            assert!(current_lora_execution(second_id).is_none());
        });
        assert!(!has_active_lora_execution());
        assert!(current_lora_execution(first_id).is_none());
    }

    #[test]
    fn row_range_scopes_all_executions_and_restores_routes() -> Result<()> {
        let first_id = LoraLayerRegistry::new().runtime_id();
        let second_id = LoraLayerRegistry::new().runtime_id();
        let first = Arc::new(LoraExecution::new(
            first_id,
            vec![Some(1), None, Some(3), Some(3)],
        ));
        let second = Arc::new(LoraExecution::new(
            second_id,
            vec![Some(5), Some(6), Some(6), None],
        ));

        with_lora_execution(Some(first), || {
            with_lora_execution(Some(second), || {
                with_lora_execution_row_range(1..4, || {
                    let first = current_lora_execution(first_id).unwrap();
                    let second = current_lora_execution(second_id).unwrap();
                    assert_eq!(optional_slots(first.row_slots()), [None, Some(3), Some(3)]);
                    assert_eq!(first.rows_by_slot()[&3].as_ref(), &[1, 2]);
                    assert_eq!(optional_slots(second.row_slots()), [Some(6), Some(6), None]);
                    assert_eq!(second.rows_by_slot()[&6].as_ref(), &[0, 1]);
                    Ok(())
                })?;

                assert_eq!(
                    optional_slots(current_lora_execution(first_id).unwrap().row_slots()),
                    [Some(1), None, Some(3), Some(3)]
                );
                assert_eq!(
                    optional_slots(current_lora_execution(second_id).unwrap().row_slots()),
                    [Some(5), Some(6), Some(6), None]
                );
                Result::<()>::Ok(())
            })
        })
    }

    #[test]
    fn repeated_row_scope_expands_one_route() -> Result<()> {
        let runtime_id = LoraLayerRegistry::new().runtime_id();
        let execution = Arc::new(LoraExecution::new(runtime_id, vec![Some(3), None, Some(7)]));
        with_lora_execution(Some(execution), || {
            with_lora_execution_repeated_row(2, 4, || {
                let scoped = current_lora_execution(runtime_id).unwrap();
                assert_eq!(
                    optional_slots(scoped.row_slots()),
                    [Some(7), Some(7), Some(7), Some(7)]
                );
                assert_eq!(scoped.rows_by_slot()[&7].as_ref(), &[0, 1, 2, 3]);
                Ok(())
            })
        })
    }

    #[test]
    fn row_remaps_reuse_execution_local_resources() -> Result<()> {
        let (registry, site) = finalized_site()?;
        let mut execution =
            LoraExecution::new(registry.runtime_id(), vec![Some(3), None, Some(7), Some(7)]);
        let range = LoraRowRemap::Range { start: 1, end: 4 };
        let first = execution.remap_rows(range)?;
        let second = execution.remap_rows(range)?;
        let repeated = execution.remap_rows(LoraRowRemap::Repeat { row: 2, rows: 3 })?;

        assert!(Arc::ptr_eq(&first, &second));
        assert!(!Arc::ptr_eq(&first, &repeated));
        assert_eq!(optional_slots(first.row_slots()), [None, Some(7), Some(7)]);
        assert_eq!(
            optional_slots(repeated.row_slots()),
            [Some(7), Some(7), Some(7)]
        );
        execution.insert(&site, 7, scalar_weights(2.0)?)?;
        let refreshed = execution.remap_rows(range)?;
        assert!(!Arc::ptr_eq(&first, &refreshed));
        assert!(refreshed.site_is_active(&site)?);
        Ok(())
    }

    #[test]
    fn row_scope_rejects_out_of_range_routes_without_running() {
        let runtime_id = LoraLayerRegistry::new().runtime_id();
        let execution = Arc::new(LoraExecution::new(runtime_id, vec![Some(1), Some(2)]));
        let called = Cell::new(false);
        let result = with_lora_execution(Some(execution.clone()), || {
            with_lora_execution_row_range(1..3, || {
                called.set(true);
                Result::<()>::Ok(())
            })
        });
        assert!(result.is_err());
        assert!(!called.get());
        let result = with_lora_execution(Some(execution), || {
            with_lora_execution_repeated_row(2, 4, || {
                called.set(true);
                Result::<()>::Ok(())
            })
        });
        assert!(result.is_err());
        assert!(!called.get());
        assert!(current_lora_execution(runtime_id).is_none());
        let invalid_range = std::ops::Range { start: 2, end: 1 };
        let result = with_lora_execution_row_range(invalid_range, || {
            called.set(true);
            Result::<()>::Ok(())
        });
        assert!(result.is_err());
        assert!(!called.get());
    }

    #[test]
    fn suspension_hides_every_scope_and_restores_them() {
        let registry = LoraLayerRegistry::new();
        let outer = Arc::new(LoraExecution::new(registry.runtime_id(), vec![Some(1)]));
        let inner = Arc::new(LoraExecution::new(registry.runtime_id(), vec![Some(2); 3]));
        with_lora_execution(Some(outer.clone()), || {
            with_lora_execution(Some(inner.clone()), || {
                without_lora_execution(|| {
                    assert!(!has_active_lora_execution());
                    assert!(current_lora_execution(registry.runtime_id()).is_none());
                    with_lora_execution(Some(outer.clone()), || {
                        let current = current_lora_execution(registry.runtime_id()).unwrap();
                        assert!(Arc::ptr_eq(&current, &outer));
                    });
                    assert!(!has_active_lora_execution());
                });
                let current = current_lora_execution(registry.runtime_id()).unwrap();
                assert!(Arc::ptr_eq(&current, &inner));
            });
            let current = current_lora_execution(registry.runtime_id()).unwrap();
            assert!(Arc::ptr_eq(&current, &outer));
        });
        assert!(!has_active_lora_execution());
    }

    #[test]
    fn suspension_is_lifted_after_panic() {
        let registry = LoraLayerRegistry::new();
        let execution = Arc::new(LoraExecution::new(registry.runtime_id(), vec![Some(1)]));
        with_lora_execution(Some(execution.clone()), || {
            let result = std::panic::catch_unwind(|| {
                without_lora_execution(|| panic!("suspended scope panic"));
            });
            assert!(result.is_err());
            let current = current_lora_execution(registry.runtime_id()).unwrap();
            assert!(Arc::ptr_eq(&current, &execution));
        });
        assert!(!has_active_lora_execution());
    }

    #[test]
    fn scope_is_restored_after_panic() {
        let runtime_id = LoraLayerRegistry::new().runtime_id();
        let execution = Arc::new(LoraExecution::new(runtime_id, vec![Some(1)]));
        let result = catch_unwind(AssertUnwindSafe(|| {
            with_lora_execution(Some(execution), || panic!("test panic"));
        }));
        assert!(result.is_err());
        assert!(current_lora_execution(runtime_id).is_none());
    }

    #[test]
    fn row_scope_is_restored_after_panic() {
        let runtime_id = LoraLayerRegistry::new().runtime_id();
        let execution = Arc::new(LoraExecution::new(
            runtime_id,
            vec![Some(1), Some(2), Some(3)],
        ));
        with_lora_execution(Some(execution), || {
            let result = catch_unwind(AssertUnwindSafe(|| {
                let _: Result<()> =
                    with_lora_execution_row_range(1..3, || panic!("row scope panic"));
            }));
            assert!(result.is_err());
            assert_eq!(
                optional_slots(current_lora_execution(runtime_id).unwrap().row_slots()),
                [Some(1), Some(2), Some(3)]
            );
        });
        assert!(current_lora_execution(runtime_id).is_none());
    }

    #[test]
    fn scopes_are_thread_local() {
        let first_id = LoraLayerRegistry::new().runtime_id();
        let second_id = LoraLayerRegistry::new().runtime_id();
        let first = Arc::new(LoraExecution::new(first_id, vec![Some(1)]));
        let second = Arc::new(LoraExecution::new(second_id, vec![Some(2)]));

        let a = std::thread::spawn(move || {
            with_lora_execution(Some(first), || {
                assert!(current_lora_execution(first_id).is_some());
                assert!(current_lora_execution(second_id).is_none());
            });
        });
        let b = std::thread::spawn(move || {
            with_lora_execution(Some(second), || {
                assert!(current_lora_execution(second_id).is_some());
                assert!(current_lora_execution(first_id).is_none());
            });
        });
        a.join().unwrap();
        b.join().unwrap();
    }

    #[test]
    fn duplicate_insert_does_not_replace_installed_weights() -> Result<()> {
        let (registry, site) = finalized_site()?;
        let mut execution = LoraExecution::new(registry.runtime_id(), vec![Some(3)]);
        execution.insert(&site, 3, scalar_weights(2.0)?)?;
        assert!(execution.insert(&site, 3, scalar_weights(7.0)?).is_err());
        let installed = execution
            .weights(&site, 3)?
            .expect("first weights remain installed");
        assert_eq!(installed.a.to_vec2::<f32>()?, vec![vec![2.0]]);
        Ok(())
    }

    #[test]
    fn persistent_adapter_table_routes_installed_weights() -> Result<()> {
        let (registry, site) = finalized_site()?;
        let adapter = adapter_weights(&registry, site.clone(), 2.0)?;
        let mut execution = LoraExecution::new(registry.runtime_id(), vec![Some(3)]);
        execution.insert_adapter(3, adapter)?;

        assert!(execution.site_is_active(&site)?);
        let installed = execution
            .weights(&site, 3)?
            .expect("adapter table contains site weights");
        assert_eq!(installed.a.to_vec2::<f32>()?, vec![vec![2.0]]);
        Ok(())
    }

    #[test]
    fn site_activity_follows_the_resident_set() -> Result<()> {
        let (registry, site) = finalized_site()?;
        let adapter = adapter_weights(&registry, site.clone(), 2.0)?;
        let arena = Arc::new(LoraExecutionArena::new());
        let execution = |arena: &Arc<LoraExecutionArena>| {
            LoraExecution::new_with_arena(registry.runtime_id(), vec![Some(3)], arena.clone())
        };
        assert!(!execution(&arena).site_is_active(&site)?);

        arena.install_adapter(4, adapter.clone())?;
        let resident = execution(&arena);
        assert!(resident.site_is_active(&site)?);
        assert!(!resident.site_is_routed(&site)?);
        let routed =
            LoraExecution::new_with_arena(registry.runtime_id(), vec![Some(4)], arena.clone());
        assert!(routed.site_is_routed(&site)?);
        assert!(execution(&arena)
            .with_staged_row_slots([])
            .site_is_routed(&site)?);
        assert!(resident.weights(&site, 3)?.is_none());
        assert!(resident.weights(&site, 4)?.is_some());

        let installed_epoch = arena.epoch();
        arena.release_adapter(4, &adapter);
        assert_ne!(arena.epoch(), installed_epoch);
        assert!(!execution(&arena).site_is_active(&site)?);
        assert!(resident.site_is_active(&site)?);
        assert_eq!(resident.resident().epoch(), installed_epoch);
        Ok(())
    }

    #[test]
    fn slot_reuse_replaces_the_resident_adapter() -> Result<()> {
        let (registry, site) = finalized_site()?;
        let first = adapter_weights(&registry, site.clone(), 2.0)?;
        let second = adapter_weights(&registry, site.clone(), 5.0)?;
        let arena = LoraExecutionArena::with_slot_capacity(2);
        arena.install_adapter(1, first.clone())?;
        assert!(arena.install_adapter(2, second.clone()).is_err());
        arena.install_adapter(1, second.clone())?;
        arena.release_adapter(1, &first);

        let resident = arena.resident();
        let installed = resident.adapter(1).expect("reused slot stays resident");
        assert!(Arc::ptr_eq(installed, &second));
        assert_eq!(resident.capacity(), 2);
        Ok(())
    }

    #[test]
    fn adapter_table_rejects_duplicate_sites() -> Result<()> {
        let (registry, site) = finalized_site()?;
        let weights = LoraAdapterWeights::new(
            registry.runtime_id(),
            vec![
                (site.clone(), scalar_weights(2.0)?),
                (site, scalar_weights(7.0)?),
            ],
        );
        assert!(weights.is_err());
        Ok(())
    }

    #[test]
    fn adapter_tables_must_match_their_runtime() -> Result<()> {
        let (registry, _) = finalized_site()?;
        let (foreign_registry, foreign_site) = finalized_site()?;
        assert!(LoraAdapterWeights::new(
            registry.runtime_id(),
            vec![(foreign_site.clone(), scalar_weights(2.0)?)],
        )
        .is_err());

        let foreign_adapter = adapter_weights(&foreign_registry, foreign_site, 2.0)?;
        let mut execution = LoraExecution::new(registry.runtime_id(), vec![Some(3)]);
        assert!(execution.insert_adapter(3, foreign_adapter).is_err());
        Ok(())
    }

    #[test]
    fn adapter_table_installation_is_unique_per_slot() -> Result<()> {
        let (registry, site) = finalized_site()?;
        let first = adapter_weights(&registry, site.clone(), 2.0)?;
        let second = adapter_weights(&registry, site.clone(), 7.0)?;
        let mut execution = LoraExecution::new(registry.runtime_id(), vec![Some(3)]);
        execution.insert_adapter(3, first)?;

        assert!(execution.insert_adapter(3, second).is_err());
        assert!(execution.insert(&site, 3, scalar_weights(7.0)?).is_err());
        let installed = execution
            .weights(&site, 3)?
            .expect("first adapter table remains installed");
        assert_eq!(installed.a.to_vec2::<f32>()?, vec![vec![2.0]]);
        Ok(())
    }

    #[test]
    fn adapter_table_owns_linear_and_expert_weights() -> Result<()> {
        let registry = LoraLayerRegistry::new();
        let linear = registry.register(
            crate::LoraSiteKey::new("proj"),
            crate::LoraLinearSpec::replicated(1, 1),
            candle_core::DType::F32,
            candle_core::Device::Cpu,
        )?;
        let expert = registry.register_expert(
            crate::LoraSiteKey::new("experts"),
            LoraExpertSiteSpec::new(
                1,
                1,
                1,
                LoraExpertProjectionNames::new("gate", "up", "down"),
                Shard::default(),
                Shard::default(),
            )?,
            candle_core::DType::F32,
            candle_core::Device::Cpu,
        )?;
        registry.finalize()?;
        let expert_projection = LoraExpertProjectionWeights::new(
            Tensor::new(&[[[2f32]]], &candle_core::Device::Cpu)?,
            Tensor::new(&[[[3f32]]], &candle_core::Device::Cpu)?,
            Tensor::new(&[0.5f32], &candle_core::Device::Cpu)?,
        )?;
        let expert_weights = LoraExpertWeights::new(&expert, Some(expert_projection), None, None)?;
        let adapter = Arc::new(LoraAdapterWeights::new(
            registry.runtime_id(),
            DynamicLoraWeights {
                linear: vec![(linear.clone(), scalar_weights(2.0)?)],
                experts: vec![(expert.clone(), expert_weights)],
            },
        )?);
        let mut execution = LoraExecution::new(registry.runtime_id(), vec![Some(3)]);
        execution.insert_adapter(3, adapter)?;

        assert!(execution.site_is_active(&linear)?);
        assert!(execution.expert_site_is_active(&expert)?);
        assert!(execution.weights(&linear, 3)?.is_some());
        assert!(execution.expert_weights(&expert, 3)?.is_some());
        Ok(())
    }

    #[test]
    fn expert_weights_cannot_be_rebound_to_another_site() -> Result<()> {
        let registry = LoraLayerRegistry::new();
        let spec = || {
            LoraExpertSiteSpec::new(
                1,
                1,
                1,
                LoraExpertProjectionNames::new("gate", "up", "down"),
                Shard::default(),
                Shard::default(),
            )
        };
        let first = registry.register_expert(
            crate::LoraSiteKey::new("first.experts"),
            spec()?,
            candle_core::DType::F32,
            candle_core::Device::Cpu,
        )?;
        let second = registry.register_expert(
            crate::LoraSiteKey::new("second.experts"),
            spec()?,
            candle_core::DType::F32,
            candle_core::Device::Cpu,
        )?;
        registry.finalize()?;
        let projection = LoraExpertProjectionWeights::new(
            Tensor::new(&[[[1f32]]], &candle_core::Device::Cpu)?,
            Tensor::new(&[[[1f32]]], &candle_core::Device::Cpu)?,
            Tensor::new(&[1f32], &candle_core::Device::Cpu)?,
        )?;
        let weights = LoraExpertWeights::new(&first, Some(projection), None, None)?;

        assert!(LoraAdapterWeights::new(
            registry.runtime_id(),
            DynamicLoraWeights {
                linear: Vec::new(),
                experts: vec![(second, weights)],
            },
        )
        .is_err());
        Ok(())
    }

    #[test]
    fn site_weights_block_adapter_table_for_the_same_slot() -> Result<()> {
        let (registry, site) = finalized_site()?;
        let adapter = adapter_weights(&registry, site.clone(), 7.0)?;
        let mut execution = LoraExecution::new(registry.runtime_id(), vec![Some(3)]);
        execution.insert(&site, 3, scalar_weights(2.0)?)?;

        assert!(execution.insert_adapter(3, adapter).is_err());
        let installed = execution
            .weights(&site, 3)?
            .expect("site weights remain installed");
        assert_eq!(installed.a.to_vec2::<f32>()?, vec![vec![2.0]]);
        Ok(())
    }

    #[test]
    fn sites_from_another_runtime_are_rejected() -> Result<()> {
        let (registry, _) = finalized_site()?;
        let (_, foreign_site) = finalized_site()?;
        let mut execution = LoraExecution::new(registry.runtime_id(), vec![Some(0)]);
        assert!(execution
            .insert(&foreign_site, 0, scalar_weights(2.0)?)
            .is_err());
        assert!(execution.site_is_active(&foreign_site).is_err());
        Ok(())
    }
}
