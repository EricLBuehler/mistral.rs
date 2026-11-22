//! Speculative decoding for Inkling 2 with the block drafter that ships next to its checkpoint.

use std::{collections::HashMap, path::Path, sync::Arc};

use candle_core::{Result, Tensor};

use super::{
    config::DrafterConfig,
    drafter::{Drafter, DrafterTarget, SequenceContext},
    text::{DrafterDecodeState, TextModel},
    Inkling2Model,
};
use crate::prefix_cacher::PagedAuxiliaryPrefixState;
use crate::speculative::{
    autotuner::{auto_depth_graph_plans, depths_up_to, PLAIN_DEPTH},
    SpeculativeAttachInfo, SpeculativeBatchPlan, SpeculativeCommitRow, SpeculativeConfig,
    SpeculativeGraphPlan, SpeculativeGraphState, SpeculativePrefillCtx, SpeculativePrefixReplay,
    SpeculativeProposal, SpeculativeProposalBatch, SpeculativeProposeBatchCtx, SpeculativeSkipCtx,
    SpeculativeTargetMixin,
};

// Depths below the drafter's block the autotuner may pick; the plain step leaves a hard sequence undrafted.
const AUTO_DEPTHS: [usize; 4] = [PLAIN_DEPTH, 1, 2, 3];
// Graphed at every batch size; the other depths only for small batches.
const AUTO_PRIMARY_DEPTH: usize = 3;

pub(super) struct Speculation {
    drafter: Drafter,
    contexts: HashMap<usize, SequenceContext>,
    // most drafts per step, zero until a proposer is attached
    drafts: usize,
    auto_depth: bool,
}

// The drafter's view of a cached prompt prefix.
struct DrafterPrefixState {
    context: SequenceContext,
}

impl PagedAuxiliaryPrefixState for DrafterPrefixState {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn bytes(&self) -> usize {
        self.context.bytes()
    }
}

// One sequence's place in the last target forward.
struct TargetRows {
    seq_id: usize,
    base_len: usize,
    batch_idx: usize,
    committed: usize,
}

impl Speculation {
    // Feeds the rows the target committed since the drafter last saw the sequence; false leaves it undrafted.
    fn sync_context(&mut self, taps: &[Tensor], rows: TargetRows) -> Result<bool> {
        let missing = self
            .contexts
            .get(&rows.seq_id)
            .and_then(|context| rows.base_len.checked_sub(context.len()))
            .filter(|&missing| missing <= rows.committed);
        let (Some(missing), Some(context)) = (missing, self.contexts.get_mut(&rows.seq_id)) else {
            self.contexts.remove(&rows.seq_id);
            return Ok(false);
        };
        if missing > 0 {
            let rows = tap_rows(taps, rows.batch_idx, rows.committed - missing, missing)?;
            self.drafter.append(context, &rows)?;
        }
        Ok(true)
    }

    fn auto_depths(&self) -> Vec<usize> {
        depths_up_to(&AUTO_DEPTHS, self.drafts)
    }

    // A chunk that does not continue the context leaves the sequence undrafted.
    fn prefill_chunk(&mut self, seq_id: usize, start: usize, rows: &[Tensor]) -> Result<()> {
        if start == 0 {
            self.contexts.insert(seq_id, self.drafter.new_context());
        }
        let Some(context) = self
            .contexts
            .get_mut(&seq_id)
            .filter(|context| context.len() == start)
        else {
            self.contexts.remove(&seq_id);
            return Ok(());
        };
        self.drafter.append(context, rows)
    }

    // Rows count prompt positions, so media placeholder rows are covered like text rows.
    fn checkpoint(
        &self,
        seq_id: usize,
        cached_tokens: usize,
    ) -> Result<Option<DrafterPrefixState>> {
        let context = self
            .contexts
            .get(&seq_id)
            .filter(|context| self.drafts > 0 && context.len() == cached_tokens);
        context
            .map(|context| {
                Ok(DrafterPrefixState {
                    context: context.duplicate()?,
                })
            })
            .transpose()
    }

    fn restore(
        &mut self,
        seq_id: usize,
        cached_tokens: usize,
        state: &DrafterPrefixState,
    ) -> Result<()> {
        if state.context.len() != cached_tokens {
            candle_core::bail!(
                "Inkling2 drafter checkpoint covers {} tokens, expected {cached_tokens}",
                state.context.len()
            );
        }
        self.contexts.insert(seq_id, state.context.duplicate()?);
        Ok(())
    }
}

impl Speculation {
    pub(super) fn load(cfg: &DrafterConfig, weights: &Path, text: &TextModel) -> Result<Self> {
        let drafter = Drafter::load(
            cfg,
            weights,
            DrafterTarget {
                lm_head: text.lm_head(),
                unpadded_vocab_size: text.unpadded_vocab_size(),
                num_visits: text.num_visits(),
                max_positions: text.max_seq_len(),
                device: text.device(),
                dtype: text.dtype(),
            },
        )?;
        Ok(Self {
            drafter,
            contexts: HashMap::new(),
            drafts: 0,
            auto_depth: false,
        })
    }
}

// Rows [start, start + len) of one batch entry of every tap, each [len, hidden].
fn tap_rows(taps: &[Tensor], batch_idx: usize, start: usize, len: usize) -> Result<Vec<Tensor>> {
    taps.iter()
        .map(|tap| tap.get(batch_idx)?.narrow(0, start, len))
        .collect()
}

impl Inkling2Model {
    fn drafts(&self) -> usize {
        self.speculation
            .as_ref()
            .map_or(0, |speculation| speculation.drafts)
    }
}

impl SpeculativeTargetMixin for Inkling2Model {
    fn attach_speculative(
        &mut self,
        config: SpeculativeConfig,
    ) -> Result<Option<SpeculativeAttachInfo>> {
        let SpeculativeConfig::Mtp(config) = config else {
            if let Some(speculation) = &mut self.speculation {
                speculation.drafts = 0;
                speculation.contexts.clear();
            }
            self.text.set_drafter_tap_visits(Vec::new());
            return Ok(None);
        };
        if !config.is_builtin() {
            candle_core::bail!("Inkling2 supports only the drafter shipped with its checkpoint.");
        }
        let Some(speculation) = &mut self.speculation else {
            candle_core::bail!(
                "The Inkling2 drafter was not loaded; pass `--mtp` when loading the model."
            );
        };
        let max_drafts = speculation.drafter.max_drafts();
        let drafts = config.n_predict.unwrap_or(max_drafts);
        if drafts == 0 || drafts > max_drafts {
            candle_core::bail!(
                "The Inkling2 drafter proposes 1 to {max_drafts} tokens per step, got {drafts}."
            );
        }
        speculation.drafts = drafts;
        speculation.auto_depth = config.n_predict.is_none();
        self.text
            .set_drafter_tap_visits(speculation.drafter.tap_visits().to_vec());
        let depth = if speculation.auto_depth {
            format!("autotuned depth <= {drafts}")
        } else {
            format!("depth {drafts}")
        };
        Ok(Some(SpeculativeAttachInfo::mtp(
            format!("built-in block drafter, {depth}"),
            drafts,
        )))
    }

    fn has_speculative_proposer(&self) -> bool {
        self.drafts() > 0
    }

    fn supports_speculative_prompt_bootstrap(&self) -> bool {
        self.drafts() > 0
    }

    // The drafter attends to target features of every earlier row; without its checkpoint they are recomputed.
    fn speculative_prefix_replay(&self) -> SpeculativePrefixReplay {
        if self.drafts() > 0 {
            SpeculativePrefixReplay::Full
        } else {
            SpeculativePrefixReplay::NotRequired
        }
    }

    fn supports_paged_auxiliary_prefix_state(&self) -> bool {
        self.drafts() > 0
    }

    fn capture_paged_auxiliary_prefix_state(
        &mut self,
        sequence_id: usize,
        cached_tokens: usize,
    ) -> Result<Option<Arc<dyn PagedAuxiliaryPrefixState>>> {
        let Some(speculation) = &self.speculation else {
            return Ok(None);
        };
        Ok(speculation
            .checkpoint(sequence_id, cached_tokens)?
            .map(|state| Arc::new(state) as Arc<dyn PagedAuxiliaryPrefixState>))
    }

    fn restore_paged_auxiliary_prefix_state(
        &mut self,
        sequence_id: usize,
        cached_tokens: usize,
        state: &dyn PagedAuxiliaryPrefixState,
    ) -> Result<()> {
        let state = state
            .as_any()
            .downcast_ref::<DrafterPrefixState>()
            .ok_or_else(|| candle_core::Error::msg("foreign prefix checkpoint for Inkling2"))?;
        let Some(speculation) = &mut self.speculation else {
            candle_core::bail!("Inkling2 drafter checkpoint restored without a drafter");
        };
        speculation.restore(sequence_id, cached_tokens, state)
    }

    fn speculative_plan(&self, _batch_size: usize) -> Option<SpeculativeBatchPlan> {
        let drafts = self.drafts();
        (drafts > 0).then(|| SpeculativeBatchPlan::new(drafts).without_target_hiddens())
    }

    fn speculative_depth_candidates(&self) -> Vec<usize> {
        self.speculation
            .as_ref()
            .filter(|speculation| speculation.auto_depth && speculation.drafts > 0)
            .map_or_else(Vec::new, Speculation::auto_depths)
    }

    fn speculative_graph_plans(&self) -> Vec<SpeculativeGraphPlan> {
        let Some(speculation) = self.speculation.as_ref().filter(|spec| spec.drafts > 0) else {
            return Vec::new();
        };
        if !speculation.auto_depth {
            return vec![SpeculativeGraphPlan::new(speculation.drafts, None)];
        }
        let depths = speculation
            .auto_depths()
            .into_iter()
            .filter(|depth| *depth != PLAIN_DEPTH)
            .collect::<Vec<_>>();
        auto_depth_graph_plans(&depths, AUTO_PRIMARY_DEPTH.min(speculation.drafts))
    }

    fn speculative_skip_step(&mut self, ctx: SpeculativeSkipCtx<'_>) -> Result<()> {
        let Some(taps) = self.text.decode_taps() else {
            return Ok(());
        };
        let Some(speculation) = self.speculation.as_mut().filter(|spec| spec.drafts > 0) else {
            return Ok(());
        };
        for (row, seq_id) in ctx.seq_ids.iter().enumerate() {
            let (batch_idx, committed) = ctx.target_rows[row];
            speculation.sync_context(
                &taps,
                TargetRows {
                    seq_id: *seq_id,
                    base_len: ctx.base_lens[row],
                    batch_idx,
                    committed,
                },
            )?;
        }
        Ok(())
    }

    fn release_speculative_sequences(&mut self, seq_ids: &[usize]) -> Result<()> {
        if let Some(speculation) = &mut self.speculation {
            for seq_id in seq_ids {
                speculation.contexts.remove(seq_id);
            }
        }
        Ok(())
    }

    fn speculative_prefill(&mut self, ctx: SpeculativePrefillCtx<'_>) -> Result<()> {
        let Some(taps) = self.text.prefill_taps() else {
            return Ok(());
        };
        let Some(speculation) = self.speculation.as_mut().filter(|spec| spec.drafts > 0) else {
            return Ok(());
        };
        for ((seq_id, &batch_idx), &(start, end)) in ctx
            .seq_ids
            .iter()
            .zip(ctx.batch_indices)
            .zip(ctx.chunk_ranges)
        {
            let rows = tap_rows(&taps, batch_idx, 0, end - start)?;
            speculation.prefill_chunk(*seq_id, start, &rows)?;
        }
        Ok(())
    }

    fn speculative_propose(
        &mut self,
        ctx: SpeculativeProposeBatchCtx<'_>,
    ) -> Result<Option<SpeculativeProposalBatch>> {
        let Some(taps) = self.text.decode_taps() else {
            return Ok(None);
        };
        let Some(speculation) = self
            .speculation
            .as_mut()
            .filter(|spec| (1..=spec.drafts).contains(&ctx.proposal_len))
        else {
            return Ok(None);
        };
        let mut drafted = Vec::with_capacity(ctx.seq_ids.len());
        for (row, seq_id) in ctx.seq_ids.iter().enumerate() {
            let (batch_idx, committed) = ctx.target_rows[row];
            let synced = speculation.sync_context(
                &taps,
                TargetRows {
                    seq_id: *seq_id,
                    base_len: ctx.base_lens[row],
                    batch_idx,
                    committed,
                },
            )?;
            if synced {
                drafted.push(row);
            }
        }
        let mut proposals = ctx
            .seq_ids
            .iter()
            .map(|_| Vec::new())
            .collect::<Vec<Vec<u32>>>();
        if !drafted.is_empty() {
            let anchors = drafted
                .iter()
                .map(|&row| ctx.sampled_tokens[row])
                .collect::<Vec<_>>();
            let anchors = Tensor::from_vec(anchors, drafted.len(), self.text.device())?;
            let anchor_embeds = self.text.embed(&anchors.unsqueeze(1)?)?;
            let contexts = drafted
                .iter()
                .map(|&row| &speculation.contexts[&ctx.seq_ids[row]])
                .collect::<Vec<_>>();
            // the one host read of the step
            let drafts = speculation
                .drafter
                .draft(
                    &contexts,
                    &anchors,
                    &anchor_embeds,
                    self.text.lm_head(),
                    ctx.proposal_len,
                )?
                .to_vec2::<u32>()?;
            for (row, tokens) in drafted.into_iter().zip(drafts) {
                proposals[row] = tokens;
            }
        }
        Ok(Some(SpeculativeProposalBatch::new(
            proposals
                .into_iter()
                .map(SpeculativeProposal::new)
                .collect(),
        )))
    }

    fn speculative_commit(&mut self, rows: &[SpeculativeCommitRow]) -> Result<()> {
        self.text.rollback_rejected_rows(rows)
    }

    fn take_speculative_graph_state(&self) -> Option<Box<dyn SpeculativeGraphState>> {
        self.text
            .take_drafter_state()
            .map(|state| Box::new(state) as Box<dyn SpeculativeGraphState>)
    }

    fn install_speculative_graph_state(&self, state: &dyn SpeculativeGraphState) -> Result<()> {
        let state = state
            .as_any()
            .downcast_ref::<DrafterDecodeState>()
            .ok_or_else(|| {
                candle_core::Error::msg("foreign speculative graph state for Inkling2")
            })?;
        self.text.install_drafter_state(state);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        super::drafter::tests::{drafter, lm_head, random, rows, weights, BLOCK, HIDDEN},
        *,
    };
    use candle_core::Device;

    const TAPS: usize = 4;
    const IMAGE_ROWS: usize = 7;
    const TEXT_ROWS: usize = 5;
    const BOUNDARY: usize = IMAGE_ROWS + TEXT_ROWS;
    const SUFFIX_ROWS: usize = 3;
    const CACHED_SEQ: usize = 1;
    const RESUMED_SEQ: usize = 2;
    const ANCHOR: u32 = 5;

    fn prompt_taps() -> Vec<Tensor> {
        (0..TAPS)
            .map(|_| random(&[BOUNDARY + SUFFIX_ROWS, HIDDEN]))
            .collect()
    }

    #[test]
    fn a_checkpoint_over_image_rows_resumes_like_a_full_replay() -> Result<()> {
        let tensors = weights();
        let head = lm_head();
        let mut speculation = Speculation {
            drafter: drafter(&tensors, &head),
            contexts: HashMap::new(),
            drafts: BLOCK - 1,
            auto_depth: false,
        };
        let taps = prompt_taps();

        speculation.prefill_chunk(CACHED_SEQ, 0, &rows(&taps, 0, IMAGE_ROWS))?;
        assert!(speculation.checkpoint(CACHED_SEQ, BOUNDARY)?.is_none());
        speculation.prefill_chunk(CACHED_SEQ, IMAGE_ROWS, &rows(&taps, IMAGE_ROWS, TEXT_ROWS))?;
        let checkpoint = speculation
            .checkpoint(CACHED_SEQ, BOUNDARY)?
            .expect("the context ends at the boundary");
        assert_eq!(checkpoint.context.len(), BOUNDARY);
        speculation.prefill_chunk(CACHED_SEQ, BOUNDARY, &rows(&taps, BOUNDARY, SUFFIX_ROWS))?;

        assert!(speculation
            .restore(RESUMED_SEQ, BOUNDARY - 1, &checkpoint)
            .is_err());
        speculation.restore(RESUMED_SEQ, BOUNDARY, &checkpoint)?;
        speculation.prefill_chunk(RESUMED_SEQ, BOUNDARY, &rows(&taps, BOUNDARY, SUFFIX_ROWS))?;

        let anchor = Tensor::new(&[ANCHOR], &Device::Cpu)?;
        let anchor_embed = random(&[1, 1, HIDDEN]);
        let draft = |seq_id: usize| {
            speculation
                .drafter
                .draft(
                    &[&speculation.contexts[&seq_id]],
                    &anchor,
                    &anchor_embed,
                    &head,
                    BLOCK - 1,
                )?
                .to_vec2::<u32>()
        };
        assert_eq!(draft(CACHED_SEQ)?, draft(RESUMED_SEQ)?);
        Ok(())
    }

    #[test]
    fn a_suffix_without_its_checkpoint_leaves_the_sequence_undrafted() -> Result<()> {
        let tensors = weights();
        let head = lm_head();
        let mut speculation = Speculation {
            drafter: drafter(&tensors, &head),
            contexts: HashMap::new(),
            drafts: BLOCK - 1,
            auto_depth: false,
        };
        let taps = prompt_taps();

        speculation.prefill_chunk(RESUMED_SEQ, BOUNDARY, &rows(&taps, BOUNDARY, SUFFIX_ROWS))?;
        assert!(!speculation.contexts.contains_key(&RESUMED_SEQ));
        assert!(speculation.checkpoint(RESUMED_SEQ, BOUNDARY)?.is_none());
        Ok(())
    }
}
