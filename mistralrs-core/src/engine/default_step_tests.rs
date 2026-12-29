use super::*;
use crate::{
    device_map::DeviceMapper,
    files::FileStore,
    kv_cache::NormalCache,
    pipeline::{
        chat_template::ChatTemplate, AnyMoePipelineMixin, CacheManagerMixin, EitherCache,
        ForwardInputsResult, GeneralMetadata, IsqPipelineMixin, MetadataMixin, Modalities,
        ModelCategory, ModelKind, PreProcessingMixin,
    },
    sampler::Sampler,
    sequence::{Sequence, SequenceGroup, SequenceInit},
};
use candle_core::{DType, Device, Tensor};
use mistralrs_quant::IsqType;
use std::{any::Any, num::NonZeroUsize};
use tokenizers::Tokenizer;
use tokio::sync::mpsc::channel;

const MAX_SEQS: usize = 4;
const PROMPT_LEN: usize = 8;
const MAX_LEN: usize = 32;
const LOG_INTERVAL: Duration = Duration::from_secs(60);
const RUNNING_ID: usize = 0;
const FAILING_ID: usize = 1;

/// Tracks which batch the model cache holds and records, for every decode step, whether it was that batch.
struct CacheTrackingPipeline {
    cache: EitherCache,
    metadata: Arc<GeneralMetadata>,
    cached_ids: std::sync::Mutex<Option<Vec<usize>>>,
    decodes_on_own_cache: Vec<bool>,
}

impl PreProcessingMixin for CacheTrackingPipeline {
    fn get_chat_template(&self) -> Option<Arc<ChatTemplate>> {
        None
    }
    fn get_input_processor_config(&self) -> Option<Arc<dyn Any>> {
        None
    }
}

impl IsqPipelineMixin for CacheTrackingPipeline {
    fn re_isq_model(&mut self, _dtype: IsqType) -> anyhow::Result<()> {
        anyhow::bail!("unsupported")
    }
}

impl CacheManagerMixin for CacheTrackingPipeline {
    fn clone_in_cache(&self, seqs: &mut [&mut Sequence]) -> candle_core::Result<()> {
        *self.cached_ids.lock().unwrap() = Some(seqs.iter().map(|seq| *seq.id()).collect());
        Ok(())
    }
    fn clone_out_cache(&self, _seqs: &mut [&mut Sequence]) {}
    fn set_none_cache(
        &self,
        _seqs: &mut [&mut Sequence],
        _reset_non_granular: bool,
        _modify_draft_cache: bool,
        _load_preallocated_cache: bool,
    ) -> candle_core::Result<()> {
        *self.cached_ids.lock().unwrap() = None;
        Ok(())
    }
    fn cache(&self) -> &EitherCache {
        &self.cache
    }
}

impl MetadataMixin for CacheTrackingPipeline {
    fn device(&self) -> Device {
        Device::Cpu
    }
    fn tokenizer(&self) -> Option<Arc<Tokenizer>> {
        None
    }
    fn name(&self) -> String {
        "test".to_string()
    }
    fn reset_non_granular_state(&self) {}
    fn get_metadata(&self) -> Arc<GeneralMetadata> {
        self.metadata.clone()
    }
    fn device_mapper(&self) -> Option<&dyn DeviceMapper> {
        None
    }
}

impl AnyMoePipelineMixin for CacheTrackingPipeline {}

#[async_trait::async_trait]
impl Pipeline for CacheTrackingPipeline {
    fn forward_inputs(
        &mut self,
        _inputs: Box<dyn Any>,
        _return_raw_logits: bool,
    ) -> candle_core::Result<ForwardInputsResult> {
        candle_core::bail!("unused")
    }

    async fn step(
        &mut self,
        input_seqs: &mut [&mut Sequence],
        is_prompt: bool,
        _return_raw_logits: bool,
        _prefix_cacher: &mut PrefixCacheManagerV2,
        _disable_eos_stop: bool,
        _rng: Arc<std::sync::Mutex<Isaac64Rng>>,
        backend_metadata: CacheBackendMetadata,
        _logger: &IntervalLogger,
    ) -> Result<Duration, candle_core::Error> {
        let CacheBackendMetadata::DefaultInstructions { pre_op, .. } = backend_metadata else {
            unreachable!("the default scheduler sends default instructions")
        };
        let ids: Vec<usize> = input_seqs.iter().map(|seq| *seq.id()).collect();
        match pre_op {
            CacheInstruction::In => self.clone_in_cache(input_seqs)?,
            CacheInstruction::Reset { .. } => {
                self.set_none_cache(input_seqs, false, false, true)?
            }
            CacheInstruction::Nothing => {}
            CacheInstruction::Out => unreachable!("not a pre-op"),
        }
        if !is_prompt {
            let on_own_cache = self.cached_ids.lock().unwrap().as_deref() == Some(&ids[..]);
            self.decodes_on_own_cache.push(on_own_cache);
        }
        if ids.contains(&FAILING_ID) {
            candle_core::bail!("step failed");
        }
        *self.cached_ids.lock().unwrap() = Some(ids);
        Ok(Duration::ZERO)
    }

    async fn sample_causal_gen(
        &self,
        _seqs: &mut [&mut Sequence],
        _logits: Vec<Tensor>,
        _prefix_cacher: &mut PrefixCacheManagerV2,
        _disable_eos_stop: bool,
        _rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    ) -> Result<(), candle_core::Error> {
        candle_core::bail!("unused")
    }

    fn category(&self) -> ModelCategory {
        ModelCategory::Text
    }
}

struct Harness {
    engine: Engine,
    pipeline: Arc<Mutex<CacheTrackingPipeline>>,
    last_completion_ids: Vec<usize>,
}

impl Harness {
    fn new() -> Self {
        let pipeline = Arc::new(Mutex::new(CacheTrackingPipeline {
            cache: EitherCache::Normal(NormalCache::new(1, MAX_LEN)),
            metadata: Arc::new(GeneralMetadata {
                max_model_len: MAX_LEN,
                llg_factory: None,
                no_kv_cache: false,
                no_prefix_cache: true,
                num_hidden_layers: 1,
                eos_tok: vec![],
                kind: ModelKind::Normal,
                is_xlora: false,
                activation_dtype: DType::F32,
                sliding_window: None,
                cache_config: None,
                cache_engine: None,
                memory_plan: None,
                #[cfg(feature = "cuda")]
                runtime_memory_reservation: None,
                model_metadata: None,
                modalities: Modalities {
                    input: vec![],
                    output: vec![],
                },
                loaded_for_uqff_write: false,
            }),
            cached_ids: std::sync::Mutex::new(None),
            decodes_on_own_cache: vec![],
        }));
        let (tx, rx) = channel(1);
        let engine = Engine::new(
            tx,
            rx,
            pipeline.clone(),
            SchedulerConfig::DefaultScheduler {
                method: DefaultSchedulerMethod::Fixed(NonZeroUsize::new(MAX_SEQS).unwrap()),
            },
            false,
            true,
            0,
            false,
            false,
            None,
            None,
            HashMap::new(),
            Arc::new(IntervalLogger::new(LOG_INTERVAL, None)),
            Arc::new(std::sync::Mutex::new(
                agentic_session::AgenticSessionStore::new(),
            )),
            FileStore::new(),
        )
        .unwrap();
        Self {
            engine,
            pipeline,
            last_completion_ids: vec![],
        }
    }

    async fn step(
        &mut self,
        completion: Vec<&mut Sequence>,
        prompt: Vec<&mut Sequence>,
    ) -> StepFlow {
        let rng = Arc::new(std::sync::Mutex::new(Isaac64Rng::seed_from_u64(0)));
        let scheduled = DefaultSchedulerOutput {
            completion: completion.into_boxed_slice(),
            prompt: prompt.into_boxed_slice(),
        };
        self.engine
            .run_default_scheduler_step(
                scheduled,
                &rng,
                &mut self.last_completion_ids,
                Instant::now(),
            )
            .await
    }

    fn decodes_on_own_cache(&self) -> Vec<bool> {
        get_mut_arcmutex!(self.pipeline)
            .decodes_on_own_cache
            .clone()
    }
}

fn sequence(id: usize) -> Sequence {
    let (responder, _) = channel(1);
    let sampler = Sampler::new(
        None,
        0,
        None,
        None,
        None,
        None,
        None,
        32,
        1.0,
        0.0,
        HashMap::new(),
        vec![],
    )
    .unwrap();
    Sequence::new_waiting(SequenceInit {
        tokens: vec![1; PROMPT_LEN],
        prompt: "prompt".to_string(),
        id,
        timestamp: 0,
        layers: 1,
        responder,
        sampler,
        stop_tokens: vec![],
        stop_strings: vec![],
        max_len: None,
        return_logprobs: false,
        is_xlora: false,
        group: Arc::new(Mutex::new(SequenceGroup::new(1, false, false, None))),
        response_index: 0,
        creation_time: 0,
        recognizer: SequenceRecognizer::None,
        suffix: None,
        prefix: None,
        input_images: None,
        input_audios: None,
        input_videos: None,
        tool_call_state: None,
        image_gen_response_format: None,
        sequence_stepping_type: SeqStepType::PromptAndDecode,
        diffusion_params: None,
        image_gen_save_file: None,
        seq_preallocated_cache: None,
        return_raw_logits: false,
        ignore_eos: false,
        eos_tokens: vec![],
        sampling_seed: None,
    })
}

#[tokio::test]
async fn decode_after_a_failed_prompt_step_reloads_the_cache() {
    let mut harness = Harness::new();
    let (mut running, mut failing) = (sequence(RUNNING_ID), sequence(FAILING_ID));
    let flow = harness.step(vec![&mut running], vec![]).await;
    assert!(matches!(flow, StepFlow::Proceed));
    let flow = harness.step(vec![], vec![&mut failing]).await;
    assert!(matches!(flow, StepFlow::Restart));
    let flow = harness.step(vec![&mut running], vec![]).await;
    assert!(matches!(flow, StepFlow::Proceed));
    assert_eq!(harness.decodes_on_own_cache(), [true, true]);
}

#[tokio::test]
async fn decode_after_a_failed_prompt_step_in_the_same_step_reloads_the_cache() {
    let mut harness = Harness::new();
    let (mut running, mut failing) = (sequence(RUNNING_ID), sequence(FAILING_ID));
    let flow = harness.step(vec![&mut running], vec![]).await;
    assert!(matches!(flow, StepFlow::Proceed));
    let flow = harness.step(vec![&mut running], vec![&mut failing]).await;
    assert!(matches!(flow, StepFlow::Restart));
    let flow = harness.step(vec![&mut running], vec![]).await;
    assert!(matches!(flow, StepFlow::Proceed));
    assert_eq!(harness.decodes_on_own_cache(), [true, true, true]);
}

#[tokio::test]
async fn decode_after_a_failed_decode_step_reloads_the_cache() {
    let mut harness = Harness::new();
    let (mut running, mut failing) = (sequence(RUNNING_ID), sequence(FAILING_ID));
    let flow = harness.step(vec![&mut running], vec![]).await;
    assert!(matches!(flow, StepFlow::Proceed));
    let flow = harness.step(vec![&mut failing], vec![]).await;
    assert!(matches!(flow, StepFlow::Restart));
    let flow = harness.step(vec![&mut running], vec![]).await;
    assert!(matches!(flow, StepFlow::Proceed));
    assert_eq!(harness.decodes_on_own_cache(), [true, true, true]);
}
