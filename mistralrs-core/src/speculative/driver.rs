use std::any::Any;
use std::sync::Arc;

use candle_core::{Result, Tensor};
use rand_isaac::Isaac64Rng;

use crate::pipeline::sampling::{
    cache_finished_sequence, finish_or_add_toks_to_seq, sample_sequence,
};
use crate::pipeline::text_models_inputs_processor::InputMetadata;
use crate::pipeline::Pipeline;
use crate::prefix_cacher::PrefixCacheManagerV2;
use crate::sequence::{Sequence, SequenceState};
use crate::IntervalLogger;

use super::autotuner::{DraftOutcome, DraftPopulation, SpeculativeAutotuner, PLAIN_DEPTH};
use super::cache::{SpeculativeCacheAccess, SpeculativeCacheGuard, SpeculativeCacheOutcome};
#[cfg(feature = "cuda")]
use super::proposer::SpeculativeProposePrepareCtx;
use super::proposer::{
    SpeculativeCommitRow, SpeculativeProposalDistribution, SpeculativeProposeBatchCtx,
    SpeculativeProposePreparation, SpeculativeSkipCtx, SpeculativeTokens,
};
use super::staging::{staged_batch_state, StagedBatchState};
#[cfg(feature = "cuda")]
use super::verifier::{
    complete_sparse_rejection_device_verify_batch, greedy_device_verify_batch,
    sparse_rejection_device_verify_batch, try_submit_sparse_rejection_device_verify_batch,
    GreedyDeviceVerifyInput, SparseRejectionVerifyInput,
};
use super::verifier::{
    finish_verified_step, DeviceVerification, VerificationInput, VerificationOutcome,
};
use super::{SpeculativeBatchObservation, SpeculativeBatchPlan, SpeculativeTargetMixin};

struct PreparedVerification {
    base_len: usize,
    proposal: SpeculativeTokens,
    proposal_distribution: Option<SpeculativeProposalDistribution>,
}

#[cfg(any(feature = "cuda", test))]
fn materialize_prepared_proposals(prepared: &mut [Option<PreparedVerification>]) -> Result<()> {
    let device_rows = prepared
        .iter()
        .enumerate()
        .filter_map(|(idx, prepared)| {
            prepared
                .as_ref()?
                .proposal
                .as_device()
                .map(|tokens| (idx, tokens.clone()))
        })
        .collect::<Vec<_>>();
    if device_rows.is_empty() {
        return Ok(());
    }
    let device = device_rows[0].1.device();
    if device_rows
        .iter()
        .any(|(_, tokens)| !tokens.device().same_device(device))
    {
        candle_core::bail!("one speculative verification batch cannot span devices");
    }
    let tensors = device_rows
        .iter()
        .map(|(_, tokens)| tokens)
        .collect::<Vec<_>>();
    let rows = Tensor::stack(&tensors, 0)?.to_vec2::<u32>()?;
    for ((idx, _), tokens) in device_rows.into_iter().zip(rows) {
        prepared[idx]
            .as_mut()
            .expect("device proposal row disappeared")
            .proposal = SpeculativeTokens::Host(tokens);
    }
    Ok(())
}

#[cfg(any(feature = "cuda", test))]
fn complete_after_preparation<T, U>(
    preparation: Result<T>,
    complete: impl FnOnce() -> Result<U>,
) -> Result<(T, U)> {
    let completion = complete();
    match preparation {
        Ok(preparation) => Ok((preparation, completion?)),
        Err(error) => Err(error),
    }
}

fn commit_then_publish_verified_batch<T>(
    target: &mut T,
    commit: impl FnOnce(&mut T) -> Result<()>,
    publish: impl FnOnce(&mut T) -> Result<()>,
) -> Result<()> {
    commit(target)?;
    publish(target)
}

pub trait SpeculativePipelineExt: Pipeline {
    fn speculative_model(&self) -> &dyn SpeculativeTargetMixin;

    fn speculative_model_mut(&mut self) -> &mut dyn SpeculativeTargetMixin;

    fn speculative_autotuner(&self) -> &std::sync::Mutex<SpeculativeAutotuner>;

    fn build_speculative_verify_inputs(&self, input_meta: InputMetadata) -> Result<Box<dyn Any>>;

    #[cfg(feature = "cuda")]
    fn cuda_sparse_rejection_workspace(
        &self,
    ) -> &std::sync::Mutex<Option<crate::speculative::CudaSparseRejectionWorkspace>>;
}

// An adapter moves the target away from what the drafter learned, so its sequences are tuned apart.
fn draft_population(seq: &Sequence) -> DraftPopulation {
    seq.adapter_lease().map_or(DraftPopulation::BASE, |lease| {
        DraftPopulation::adapter(lease.slot())
    })
}

// A proposer is its own network; target layers it borrows run without the request's adapter rows.
fn run_proposer<T>(
    model: &mut dyn SpeculativeTargetMixin,
    f: impl FnOnce(&mut dyn SpeculativeTargetMixin) -> T,
) -> T {
    mistralrs_quant::without_lora_execution(|| f(model))
}

/// The model's plan for this step, at the depth the autotuner picks for these sequences.
fn plan_speculative_step<P>(
    target: &P,
    seq_ids: &[usize],
    populations: &[DraftPopulation],
    depth_hint: Option<usize>,
) -> Option<SpeculativeBatchPlan>
where
    P: SpeculativePipelineExt,
{
    let mut plan = target.speculative_model().speculative_plan(seq_ids.len())?;
    let candidates = target.speculative_model().speculative_depth_candidates();
    let mut tuner = target
        .speculative_autotuner()
        .lock()
        .expect("speculative autotuner poisoned");
    tuner.set_candidates(&candidates);
    if tuner.is_active() && plan.proposal_len > 0 {
        for (seq_id, population) in seq_ids.iter().zip(populations) {
            tuner.enroll(*seq_id, *population);
        }
        plan.proposal_len = tuner.choose_with_hint(seq_ids, plan.proposal_len, depth_hint);
    }
    Some(plan)
}

/// Drop staged speculative proposals when the next step cannot verify them.
///
/// Staged tokens are only valid for the immediately following speculative
/// verification forward pass. If batching, cache backend choice, or another
/// constraint makes specdec unavailable for that pass, keeping them would let a
/// later step verify tokens against the wrong target state.
pub(crate) fn clear_staged_speculative_tokens(seqs: &mut [&mut Sequence]) {
    for seq in seqs.iter_mut() {
        if seq.active_staged_speculative_len() > 0 {
            metrics::counter!("mistralrs_speculative_staged_drops_total").increment(1);
        }
        seq.clear_staged_speculative_tokens();
    }
}

#[allow(clippy::too_many_arguments)]
pub async fn try_sample_speculative_causal_gen<P, C>(
    target: &mut P,
    seqs: &mut [&mut Sequence],
    logits: &[Tensor],
    batched_logits: Option<&Tensor>,
    prefix_cacher: &mut PrefixCacheManagerV2,
    disable_eos_stop: bool,
    rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    cache: &C,
    logger: &IntervalLogger,
) -> Result<bool>
where
    P: SpeculativePipelineExt,
    C: SpeculativeCacheAccess,
{
    #[cfg(not(feature = "cuda"))]
    let _ = batched_logits;

    if !target.speculative_model().has_speculative_proposer()
        || seqs.is_empty()
        || logits.len() != seqs.len()
    {
        clear_staged_speculative_tokens(seqs);
        return Ok(false);
    }

    let staged_state = staged_batch_state(seqs);
    match staged_state {
        StagedBatchState::Homogeneous(staged_len) => {
            verify_staged_batch(
                target,
                seqs,
                logits,
                batched_logits,
                staged_len,
                prefix_cacher,
                disable_eos_stop,
                rng,
                cache,
                logger,
            )
            .await?;
            Ok(true)
        }
        StagedBatchState::Mixed => {
            let depth_hint = seqs[0].speculative_depth_hint();
            trim_mixed_staged_allocations(seqs, cache)?;
            clear_staged_speculative_tokens(seqs);
            let seq_ids = seqs.iter().map(|seq| *seq.id()).collect::<Vec<_>>();
            let populations = seqs
                .iter()
                .map(|seq| draft_population(seq))
                .collect::<Vec<_>>();
            finish_plain_step(target, &seq_ids, logits)?;
            let Some(plan) = plan_speculative_step(target, &seq_ids, &populations, depth_hint)
            else {
                return Ok(false);
            };
            if plan.proposal_len == 0 {
                skip_decoded_batch(target, seqs, &seq_ids)?;
                return Ok(false);
            }
            bootstrap_staged_batch(
                target,
                seqs,
                logits,
                prefix_cacher,
                disable_eos_stop,
                rng,
                cache,
                plan,
            )
            .await?;
            Ok(true)
        }
        StagedBatchState::None => {
            let seq_ids = seqs.iter().map(|seq| *seq.id()).collect::<Vec<_>>();
            let populations = seqs
                .iter()
                .map(|seq| draft_population(seq))
                .collect::<Vec<_>>();
            finish_plain_step(target, &seq_ids, logits)?;
            let depth_hint = seqs[0].speculative_depth_hint();
            let Some(plan) = plan_speculative_step(target, &seq_ids, &populations, depth_hint)
            else {
                return Ok(false);
            };
            if plan.proposal_len == 0 {
                skip_decoded_batch(target, seqs, &seq_ids)?;
                return Ok(false);
            }
            bootstrap_staged_batch(
                target,
                seqs,
                logits,
                prefix_cacher,
                disable_eos_stop,
                rng,
                cache,
                plan,
            )
            .await?;
            Ok(true)
        }
    }
}

fn trim_mixed_staged_allocations<C>(seqs: &mut [&mut Sequence], cache: &C) -> Result<()>
where
    C: SpeculativeCacheAccess,
{
    for seq in seqs.iter_mut() {
        let staged_len = seq.active_staged_speculative_len();
        if staged_len == 0 {
            continue;
        }
        let Some(base_len) = seq.get_toks().len().checked_sub(1) else {
            continue;
        };
        let mut guard = cache.guard_for_reserved(*seq.id(), base_len, staged_len + 1);
        guard.rollback_to(seq.get_toks().len())?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn bootstrap_staged_batch<P, C>(
    target: &mut P,
    seqs: &mut [&mut Sequence],
    logits: &[Tensor],
    prefix_cacher: &mut PrefixCacheManagerV2,
    disable_eos_stop: bool,
    rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    cache: &C,
    plan: SpeculativeBatchPlan,
) -> Result<()>
where
    P: SpeculativePipelineExt,
    C: SpeculativeCacheAccess,
{
    let general_metadata = target.get_metadata();
    let use_async_pool = seqs.len() > 1;

    let mut active_indices = Vec::new();
    let mut sampled_tokens = Vec::new();
    let mut base_lens = Vec::new();
    let mut hidden_rows = Vec::new();

    for (idx, (seq, logits)) in seqs.iter_mut().zip(logits.iter()).enumerate() {
        let base_len = seq.get_toks().len();
        let return_logprobs = seq.return_logprobs();
        let eos_tok = seq.effective_eos_tokens(&general_metadata.eos_tok, disable_eos_stop);
        let anchor = sample_sequence(
            logits.clone(),
            seq,
            return_logprobs,
            eos_tok,
            general_metadata.llg_factory.clone(),
            general_metadata.max_model_len,
            rng.clone(),
            use_async_pool,
            false,
            use_async_pool,
        )
        .await?;
        let sampled_token = anchor.token;
        finish_or_add_toks_to_seq(target, prefix_cacher, seq, anchor, eos_tok, true).await?;
        if !matches!(seq.getstate(), SequenceState::Done(_)) {
            active_indices.push(idx);
            sampled_tokens.push(sampled_token);
            base_lens.push(base_len);
            hidden_rows.push((idx, 0));
        }
    }

    propose_and_stage_batch(
        target,
        seqs,
        &active_indices,
        &sampled_tokens,
        &base_lens,
        &hidden_rows,
        rng,
        cache,
        None,
        Some(plan),
    )
}

#[allow(clippy::too_many_arguments)]
async fn verify_staged_batch<P, C>(
    target: &mut P,
    seqs: &mut [&mut Sequence],
    logits: &[Tensor],
    batched_logits: Option<&Tensor>,
    staged_len: usize,
    prefix_cacher: &mut PrefixCacheManagerV2,
    disable_eos_stop: bool,
    rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    cache: &C,
    logger: &IntervalLogger,
) -> Result<()>
where
    P: SpeculativePipelineExt,
    C: SpeculativeCacheAccess,
{
    #[cfg(not(feature = "cuda"))]
    let _ = batched_logits;
    #[cfg(feature = "cuda")]
    let mut proposer_preparation: Option<Box<dyn SpeculativeProposePreparation>> = None;
    #[cfg(not(feature = "cuda"))]
    let proposer_preparation: Option<Box<dyn SpeculativeProposePreparation>> = None;

    let mut prepared = Vec::with_capacity(seqs.len());
    let mut cache_guards: Vec<Option<C::Guard>> = Vec::with_capacity(seqs.len());
    for seq in seqs.iter_mut() {
        let Some(base_len) = seq.get_toks().len().checked_sub(1) else {
            cache_guards.push(None);
            prepared.push(None);
            continue;
        };
        let proposal = seq.take_staged_speculative_tokens();
        let proposal_distribution = seq.take_staged_speculative_distribution();
        if proposal.len() != staged_len {
            if !proposal.is_empty() {
                metrics::counter!("mistralrs_speculative_staged_drops_total").increment(1);
            }
            seq.clear_staged_speculative_tokens();
            cache_guards.push(None);
            prepared.push(None);
            continue;
        }

        cache_guards.push(Some(cache.guard_for_reserved(
            *seq.id(),
            base_len,
            staged_len + 1,
        )));
        prepared.push(Some(PreparedVerification {
            base_len,
            proposal,
            proposal_distribution,
        }));
    }

    #[cfg(feature = "cuda")]
    let mut device_verifications = {
        let active_indices = prepared
            .iter()
            .enumerate()
            .filter_map(|(idx, prepared)| prepared.as_ref().map(|_| idx))
            .collect::<Vec<_>>();
        let inputs = active_indices
            .iter()
            .map(|&idx| GreedyDeviceVerifyInput {
                seq: seqs[idx],
                logits: &logits[idx],
            })
            .collect::<Vec<_>>();
        let verified = greedy_device_verify_batch(&inputs)?;
        let mut aligned = std::iter::repeat_with(|| None)
            .take(seqs.len())
            .collect::<Vec<_>>();
        for (idx, tokens) in active_indices.iter().copied().zip(verified) {
            aligned[idx] = tokens.map(DeviceVerification::TargetTokens);
        }
        let mut sparse_indices = Vec::new();
        let mut sparse_inputs = Vec::new();
        for &idx in &active_indices {
            if aligned[idx].is_some() {
                continue;
            }
            let Some(prepared) = prepared[idx].as_ref() else {
                continue;
            };
            sparse_indices.push(idx);
            sparse_inputs.push(SparseRejectionVerifyInput {
                seq: seqs[idx],
                logits: &logits[idx],
                proposal: &prepared.proposal,
                distribution: prepared.proposal_distribution.as_ref(),
            });
        }
        let batched_target_logits = batched_logits.filter(|_| {
            sparse_indices.len() == seqs.len() && sparse_indices.iter().copied().eq(0..seqs.len())
        });
        let pending_sparse = {
            let mut workspace = target
                .cuda_sparse_rejection_workspace()
                .lock()
                .expect("CUDA sparse rejection workspace mutex poisoned");
            try_submit_sparse_rejection_device_verify_batch(
                &sparse_inputs,
                batched_target_logits,
                &rng,
                &mut workspace,
            )?
        };
        let sparse_output = if let Some(pending_sparse) = pending_sparse {
            drop(sparse_inputs);
            let preparation = if sparse_indices.len() == active_indices.len()
                && sparse_indices.iter().eq(active_indices.iter())
                && active_indices.len() == seqs.len()
                && active_indices.iter().copied().eq(0..seqs.len())
            {
                let seq_ids = active_indices
                    .iter()
                    .map(|idx| *seqs[*idx].id())
                    .collect::<Vec<_>>();
                let base_lens = active_indices
                    .iter()
                    .map(|idx| {
                        prepared[*idx]
                            .as_ref()
                            .expect("active speculative row disappeared")
                            .base_len
                    })
                    .collect::<Vec<_>>();
                let target_rows = active_indices
                    .iter()
                    .map(|idx| (*idx, staged_len + 1))
                    .collect::<Vec<_>>();
                run_proposer(target.speculative_model_mut(), |model| {
                    model.speculative_prepare_propose(SpeculativeProposePrepareCtx {
                        seq_ids: &seq_ids,
                        base_lens: &base_lens,
                        target_rows: &target_rows,
                    })
                })
            } else {
                Ok(None)
            };
            let (preparation, output) = complete_after_preparation(preparation, || {
                let mut workspace = target
                    .cuda_sparse_rejection_workspace()
                    .lock()
                    .expect("CUDA sparse rejection workspace mutex poisoned");
                complete_sparse_rejection_device_verify_batch(pending_sparse, &mut workspace)
            })?;
            proposer_preparation = preparation;
            output
        } else {
            let output = {
                let mut workspace = target
                    .cuda_sparse_rejection_workspace()
                    .lock()
                    .expect("CUDA sparse rejection workspace mutex poisoned");
                sparse_rejection_device_verify_batch(
                    &sparse_inputs,
                    batched_target_logits,
                    &rng,
                    &mut workspace,
                )?
            };
            drop(sparse_inputs);
            output
        };
        for ((idx, verification), proposal) in sparse_indices
            .into_iter()
            .zip(sparse_output.verifications)
            .zip(sparse_output.materialized_proposals)
        {
            aligned[idx] = verification;
            if let Some(proposal) = proposal {
                prepared[idx]
                    .as_mut()
                    .expect("sparse proposal disappeared during verification")
                    .proposal = SpeculativeTokens::Host(proposal);
            }
        }
        materialize_prepared_proposals(&mut prepared)?;
        aligned
    };
    #[cfg(not(feature = "cuda"))]
    let mut device_verifications = std::iter::repeat_with(|| None)
        .take(seqs.len())
        .collect::<Vec<Option<DeviceVerification>>>();

    let mut outcomes: Vec<Option<VerificationOutcome>> = Vec::with_capacity(seqs.len());
    let mut cache_outcomes: Vec<Option<SpeculativeCacheOutcome>> = Vec::with_capacity(seqs.len());
    for (idx, (seq, logits)) in seqs.iter_mut().zip(logits.iter()).enumerate() {
        let Some(prepared) = prepared[idx].take() else {
            cache_outcomes.push(None);
            outcomes.push(None);
            continue;
        };
        let outcome = finish_verified_step(
            target,
            seq,
            VerificationInput {
                verify_logits: logits.clone(),
                proposal: prepared.proposal.into_vec()?,
                proposal_distribution: prepared.proposal_distribution,
                base_len: prepared.base_len,
                anchor_to_emit: None,
                device_verification: device_verifications[idx].take(),
            },
            prefix_cacher,
            disable_eos_stop,
            rng.clone(),
        )
        .await?;
        let accepted_all = outcome.accepted_drafts == outcome.proposed_drafts;
        cache_outcomes.push(Some(SpeculativeCacheOutcome {
            keep_len: outcome.keep_len,
            accepted_all,
        }));
        outcomes.push(Some(outcome));
    }
    cache.finish_verification_batch(&mut cache_guards, seqs, &cache_outcomes)?;
    let commit_rows = outcomes
        .iter()
        .enumerate()
        .filter_map(|(batch_idx, outcome)| {
            outcome.as_ref().map(|outcome| SpeculativeCommitRow {
                batch_idx,
                keep_rows: outcome.accepted_drafts + 1,
                accepted_all: outcome.accepted_drafts == outcome.proposed_drafts,
                terminal: matches!(seqs[batch_idx].getstate(), SequenceState::Done(_)),
            })
        })
        .collect::<Vec<_>>();
    commit_then_publish_verified_batch(
        target,
        |target| {
            target
                .speculative_model_mut()
                .speculative_commit(&commit_rows)
        },
        |target| {
            for (seq, outcome) in seqs.iter_mut().zip(outcomes.iter()) {
                if let Some(outcome) = outcome {
                    seq.set_num_computed_tokens(outcome.keep_len);
                    if matches!(seq.getstate(), SequenceState::Done(_)) {
                        cache_finished_sequence(target, prefix_cacher, seq)?;
                    }
                }
            }
            Ok(())
        },
    )?;

    let mut active_indices = Vec::new();
    let mut sampled_tokens = Vec::new();
    let mut base_lens = Vec::new();
    let mut hidden_rows = Vec::new();
    let mut num_drafts = 0usize;
    let mut num_draft_tokens = 0usize;
    let mut num_accepted_tokens = 0usize;
    let mut max_proposed = 0usize;
    for outcome in outcomes.iter().flatten() {
        num_drafts += 1;
        num_draft_tokens += outcome.proposed_drafts;
        num_accepted_tokens += outcome.accepted_drafts;
        max_proposed = max_proposed.max(outcome.proposed_drafts);
    }
    let mut accepted_per_pos = vec![0usize; max_proposed];
    for outcome in outcomes.iter().flatten() {
        for count in accepted_per_pos.iter_mut().take(outcome.accepted_drafts) {
            *count += 1;
        }
    }
    logger.add_speculative_stats(
        num_drafts,
        num_draft_tokens,
        num_accepted_tokens,
        &accepted_per_pos,
    );
    {
        let mut tuner = target
            .speculative_autotuner()
            .lock()
            .expect("speculative autotuner poisoned");
        if tuner.is_active() {
            let observed = outcomes
                .iter()
                .enumerate()
                .filter_map(|(idx, outcome)| {
                    outcome.as_ref().map(|outcome| DraftOutcome {
                        seq_id: *seqs[idx].id(),
                        proposed: outcome.proposed_drafts,
                        accepted: outcome.accepted_drafts,
                    })
                })
                .collect::<Vec<_>>();
            tuner.record_verification(std::time::Instant::now(), &observed);
            let finished = outcomes
                .iter()
                .enumerate()
                .filter(|(_, outcome)| {
                    outcome
                        .as_ref()
                        .is_some_and(|outcome| outcome.continuation_token.is_none())
                })
                .map(|(idx, _)| *seqs[idx].id())
                .collect::<Vec<_>>();
            tuner.release(&finished);
        }
    }
    if num_drafts > 0 {
        target
            .speculative_model()
            .speculative_observe(SpeculativeBatchObservation {
                batch_size: seqs.len(),
                proposal_len: staged_len,
                accepted_drafts: num_accepted_tokens,
                sequences: num_drafts,
                proposed_drafts: num_draft_tokens,
            });
    }
    for (idx, outcome) in outcomes.iter().enumerate() {
        let Some(outcome) = outcome else {
            continue;
        };
        let Some(continuation_token) = outcome.continuation_token else {
            continue;
        };
        active_indices.push(idx);
        sampled_tokens.push(continuation_token);
        base_lens.push(outcome.keep_len);
        hidden_rows.push((idx, outcome.accepted_drafts));
    }

    propose_and_stage_batch(
        target,
        seqs,
        &active_indices,
        &sampled_tokens,
        &base_lens,
        &hidden_rows,
        rng,
        cache,
        proposer_preparation.as_deref(),
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn propose_and_stage_batch<P, C>(
    target: &mut P,
    seqs: &mut [&mut Sequence],
    active_indices: &[usize],
    sampled_tokens: &[u32],
    base_lens: &[usize],
    hidden_rows: &[(usize, usize)],
    rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    cache: &C,
    preparation: Option<&dyn SpeculativeProposePreparation>,
    plan: Option<SpeculativeBatchPlan>,
) -> Result<()>
where
    P: SpeculativePipelineExt,
    C: SpeculativeCacheAccess,
{
    // Staging in one concrete sequence:
    //
    //   1. Target verifies [A B C D E F G].
    //   2. Drafts B..G are accepted, then the verifier samples continuation H
    //      from the last verified row. The cache contains A..G, but not H.
    //   3. We still have the target hidden state for G, and we just sampled H,
    //      so the proposer can immediately draft [I J K L M N].
    //   4. Store [I J K L M N] on the sequence. The next target decode
    //      forward consumes [H I J K L M N], appending H and verifying the
    //      staged tokens in one pass.
    //
    // In a batch, every participating sequence follows the same shape with the
    // same proposal width. Acceptance can still differ per sequence; only the
    // target forward shape is fixed.
    if active_indices.is_empty() {
        return Ok(());
    }
    let seq_ids = active_indices
        .iter()
        .map(|idx| *seqs[*idx].id())
        .collect::<Vec<_>>();
    let depth_hint = seqs[active_indices[0]].speculative_depth_hint();
    let Some(plan) = plan.or_else(|| {
        let populations = active_indices
            .iter()
            .map(|idx| draft_population(seqs[*idx]))
            .collect::<Vec<_>>();
        plan_speculative_step(target, &seq_ids, &populations, depth_hint)
    }) else {
        target
            .speculative_model_mut()
            .speculative_bypass(&seq_ids)?;
        clear_active_staged(seqs, active_indices);
        return Ok(());
    };
    let proposal_len = plan.proposal_len;
    if proposal_len == 0 {
        let target_rows = hidden_rows
            .iter()
            .map(|(batch_idx, accepted)| (*batch_idx, accepted + 1))
            .collect::<Vec<_>>();
        skip_speculative_step(
            target,
            SpeculativeSkipCtx {
                seq_ids: &seq_ids,
                base_lens,
                target_rows: &target_rows,
            },
        )?;
        clear_active_staged(seqs, active_indices);
        return Ok(());
    }

    let can_stage = {
        let sequences = active_indices
            .iter()
            .map(|idx| &*seqs[*idx] as &Sequence)
            .collect::<Vec<_>>();
        cache.can_stage_proposal(&sequences, base_lens, proposal_len)
    };
    if !can_stage {
        target
            .speculative_model_mut()
            .speculative_bypass(&seq_ids)?;
        clear_active_staged(seqs, active_indices);
        return Ok(());
    }

    let target_hiddens = if plan.needs_target_hiddens {
        match target
            .speculative_model()
            .speculative_target_hiddens(hidden_rows)?
        {
            Some(hidden) => Some(hidden),
            None => {
                target
                    .speculative_model_mut()
                    .speculative_bypass(&seq_ids)?;
                clear_active_staged(seqs, active_indices);
                return Ok(());
            }
        }
    } else {
        None
    };

    let proposal_batch = {
        let sequences = active_indices
            .iter()
            .map(|idx| &*seqs[*idx] as &Sequence)
            .collect::<Vec<_>>();
        let target_rows = hidden_rows
            .iter()
            .map(|(batch_idx, accepted)| (*batch_idx, accepted + 1))
            .collect::<Vec<_>>();
        let started = std::time::Instant::now();
        target
            .speculative_autotuner()
            .lock()
            .expect("speculative autotuner poisoned")
            .begin_step(&seq_ids, proposal_len, started);
        let ctx = SpeculativeProposeBatchCtx {
            proposal_len,
            sampled_tokens,
            sampled_tokens_emitted: true,
            seq_ids: &seq_ids,
            base_lens,
            sequences: &sequences,
            cache: cache.proposer_cache(&sequences)?,
            target_hiddens,
            target_rows: &target_rows,
            preparation,
            rng: rng.clone(),
        };
        run_proposer(target.speculative_model_mut(), |model| {
            model.speculative_propose(ctx)
        })?
    };

    let Some(proposal_batch) = proposal_batch else {
        target
            .speculative_autotuner()
            .lock()
            .expect("speculative autotuner poisoned")
            .cancel_step();
        target
            .speculative_model_mut()
            .speculative_bypass(&seq_ids)?;
        clear_active_staged(seqs, active_indices);
        return Ok(());
    };
    if proposal_batch.proposals.len() != active_indices.len() {
        candle_core::bail!(
            "speculative proposer returned {} proposals for {} active sequences",
            proposal_batch.proposals.len(),
            active_indices.len()
        );
    }

    let mut bypassed = Vec::new();
    for (idx, proposal) in active_indices.iter().zip(proposal_batch.proposals) {
        if proposal.tokens.len() == proposal_len {
            seqs[*idx].set_staged_speculative(proposal.tokens, proposal.distribution);
        } else {
            bypassed.push(*seqs[*idx].id());
            seqs[*idx].clear_staged_speculative_tokens();
        }
    }
    if !bypassed.is_empty() {
        target
            .speculative_autotuner()
            .lock()
            .expect("speculative autotuner poisoned")
            .cancel_step();
        target
            .speculative_model_mut()
            .speculative_bypass(&bypassed)?;
    }

    Ok(())
}

// Forwards return before the device finishes; sampling waits for these logits right after anyway.
fn finish_plain_step<P>(target: &P, seq_ids: &[usize], logits: &[Tensor]) -> Result<()>
where
    P: SpeculativePipelineExt,
{
    let mut tuner = target
        .speculative_autotuner()
        .lock()
        .expect("speculative autotuner poisoned");
    if tuner.times_plain_steps() {
        logits[0].device().synchronize()?;
        tuner.record_plain_step(std::time::Instant::now(), seq_ids);
    }
    Ok(())
}

fn skip_speculative_step<P>(target: &mut P, ctx: SpeculativeSkipCtx<'_>) -> Result<()>
where
    P: SpeculativePipelineExt,
{
    target
        .speculative_autotuner()
        .lock()
        .expect("speculative autotuner poisoned")
        .begin_step(ctx.seq_ids, PLAIN_DEPTH, std::time::Instant::now());
    run_proposer(target.speculative_model_mut(), |model| {
        model.speculative_skip_step(ctx)
    })
}

// Skips drafting after a forward that decoded one token for every sequence.
fn skip_decoded_batch<P>(target: &mut P, seqs: &[&mut Sequence], seq_ids: &[usize]) -> Result<()>
where
    P: SpeculativePipelineExt,
{
    let base_lens = seqs
        .iter()
        .map(|seq| seq.get_toks().len())
        .collect::<Vec<_>>();
    let target_rows = (0..seqs.len()).map(|row| (row, 1)).collect::<Vec<_>>();
    skip_speculative_step(
        target,
        SpeculativeSkipCtx {
            seq_ids,
            base_lens: &base_lens,
            target_rows: &target_rows,
        },
    )
}

fn clear_active_staged(seqs: &mut [&mut Sequence], active_indices: &[usize]) {
    for idx in active_indices {
        seqs[*idx].clear_staged_speculative_tokens();
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use candle_core::{Device, Tensor};

    use super::{
        commit_then_publish_verified_batch, complete_after_preparation,
        materialize_prepared_proposals, run_proposer, PreparedVerification,
    };
    use crate::speculative::{SpeculativeSkipCtx, SpeculativeTargetMixin, SpeculativeTokens};

    #[derive(Default)]
    struct ProposerProbe {
        saw_adapter_rows: Vec<bool>,
    }

    impl SpeculativeTargetMixin for ProposerProbe {
        fn speculative_skip_step(
            &mut self,
            _ctx: SpeculativeSkipCtx<'_>,
        ) -> candle_core::Result<()> {
            self.saw_adapter_rows
                .push(mistralrs_quant::has_active_lora_execution());
            Ok(())
        }
    }

    #[test]
    fn proposers_run_outside_the_target_adapter_scope() -> candle_core::Result<()> {
        let registry = mistralrs_quant::LoraLayerRegistry::new();
        let verify_rows = vec![Some(1); 4];
        let execution = std::sync::Arc::new(mistralrs_quant::LoraExecution::new(
            registry.runtime_id(),
            verify_rows,
        ));
        let mut probe = ProposerProbe::default();
        let skip = || SpeculativeSkipCtx {
            seq_ids: &[7],
            base_lens: &[12],
            target_rows: &[(0, 1)],
        };
        mistralrs_quant::with_lora_execution(Some(execution), || {
            probe.speculative_skip_step(skip())?;
            run_proposer(&mut probe, |model| model.speculative_skip_step(skip()))?;
            assert!(mistralrs_quant::has_active_lora_execution());
            candle_core::Result::Ok(())
        })?;
        assert_eq!(probe.saw_adapter_rows, [true, false]);
        Ok(())
    }

    #[test]
    fn materializes_device_proposals_as_one_batch() -> candle_core::Result<()> {
        let device = Device::Cpu;
        let mut prepared = vec![
            Some(PreparedVerification {
                base_len: 0,
                proposal: SpeculativeTokens::from_device(Tensor::new(&[1u32, 2], &device)?)?,
                proposal_distribution: None,
            }),
            Some(PreparedVerification {
                base_len: 0,
                proposal: SpeculativeTokens::Host(vec![3, 4]),
                proposal_distribution: None,
            }),
            Some(PreparedVerification {
                base_len: 0,
                proposal: SpeculativeTokens::from_device(Tensor::new(&[5u32, 6], &device)?)?,
                proposal_distribution: None,
            }),
        ];
        materialize_prepared_proposals(&mut prepared)?;
        let rows = prepared
            .iter()
            .map(|prepared| {
                prepared
                    .as_ref()
                    .expect("prepared row")
                    .proposal
                    .as_host()
                    .expect("host proposal")
            })
            .collect::<Vec<_>>();
        assert_eq!(rows, [&[1, 2][..], &[3, 4][..], &[5, 6][..]]);
        Ok(())
    }

    #[test]
    fn completion_runs_after_preparation_error() {
        let completed = Cell::new(false);
        let preparation = Err::<(), _>(candle_core::Error::msg("preparation failed"));
        let error = complete_after_preparation(preparation, || {
            completed.set(true);
            Ok(())
        })
        .expect_err("preparation must remain the primary error");
        assert!(completed.get());
        assert!(error.to_string().contains("preparation failed"));
    }

    #[test]
    fn recurrent_commit_precedes_finished_prefix_publication() -> candle_core::Result<()> {
        let events = std::cell::RefCell::new(Vec::new());
        commit_then_publish_verified_batch(
            &mut (),
            |_| {
                events.borrow_mut().push("commit");
                Ok(())
            },
            |_| {
                assert_eq!(*events.borrow(), vec!["commit"]);
                events.borrow_mut().push("publish");
                Ok(())
            },
        )?;
        assert_eq!(events.into_inner(), vec!["commit", "publish"]);
        Ok(())
    }
}
