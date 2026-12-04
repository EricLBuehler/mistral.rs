use candle_core::{DType, Result, Tensor};

use super::{topk_weight_reduce, Execution, PackedActivation, RoutedExperts, RoutedPackedExperts};
use crate::GluActivationType;

const METAL_SORTED_MIN_ROUTED_ROWS: usize = 64;

// Routes reordered so rows of one expert are contiguous, as the sorted gather kernels expect.
struct SortedRoutes {
    perm: Tensor,
    expert_ids: Tensor,
    token_idx: Tensor,
}

impl SortedRoutes {
    fn new(topk_ids: &Tensor, top_k: usize) -> Result<Self> {
        let ids = topk_ids.flatten_all()?.to_dtype(DType::U32)?.contiguous()?;
        let perm = crate::metal_arg_sort_u32_1d(&ids)?;
        let expert_ids = ids.gather(&perm, 0)?;
        let token_idx = perm
            .to_dtype(DType::F32)?
            .affine(
                1.0 / f64::from(u32::try_from(top_k).map_err(candle_core::Error::wrap)?),
                0.0,
            )?
            .floor()?
            .to_dtype(DType::U32)?;
        Ok(Self {
            perm,
            expert_ids,
            token_idx,
        })
    }

    // Back to token-major route order.
    fn restore(&self, sorted: &Tensor) -> Result<Tensor> {
        sorted.index_select(&crate::metal_arg_sort_u32_1d(&self.perm)?, 0)
    }
}

impl RoutedPackedExperts<'_> {
    pub(super) fn forward_metal_sorted(
        &self,
        xs: &Tensor,
        indices: &Tensor,
        activate: PackedActivation<'_>,
    ) -> Result<Option<Tensor>> {
        use crate::{afq_gather_qmm_rhs_sorted, afq_sorted_gather_supported};

        let (tokens, top_k) = indices.dims2()?;
        if !xs.device().is_metal()
            || tokens * top_k < METAL_SORTED_MIN_ROUTED_ROWS
            || self.gate_up.has_bias()
            || self.down.has_bias()
        {
            return Ok(None);
        }
        let (Some(gate_up), Some(down)) = (self.gate_up.afq_inner(), self.down.afq_inner()) else {
            return Ok(None);
        };
        if [&gate_up, &down]
            .iter()
            .any(|layer| !afq_sorted_gather_supported(layer.group_size, layer.bits))
        {
            return Ok(None);
        }
        let routes = SortedRoutes::new(indices, top_k)?;
        let x_sorted = xs.index_select(&routes.token_idx, 0)?;
        let mid = afq_gather_qmm_rhs_sorted(
            &x_sorted,
            &gate_up.w_q,
            &gate_up.scales,
            &gate_up.biases,
            &routes.expert_ids,
            gate_up.group_size,
            gate_up.bits,
        )?;
        let down_sorted = afq_gather_qmm_rhs_sorted(
            &activate(&mid, self.layout)?,
            &down.w_q,
            &down.scales,
            &down.biases,
            &routes.expert_ids,
            down.group_size,
            down.bits,
        )?;
        let hidden = down_sorted.dim(1)?;
        routes
            .restore(&down_sorted)?
            .reshape((tokens, top_k, hidden))
            .map(Some)
    }
}

impl RoutedExperts<'_> {
    pub(super) fn forward_metal_sorted(&self, forward: &Execution) -> Result<Option<Tensor>> {
        use crate::{
            afq_gather_qmm_rhs_sorted, afq_gather_qmm_rhs_sorted_gate_up,
            afq_sorted_gather_supported,
        };

        if self.members().iter().any(|member| member.has_bias()) {
            return Ok(None);
        }
        let top_k = forward.topk;
        let rows = forward.shape.num_tokens * top_k;
        if !forward.xs_flat.device().is_metal() || rows < METAL_SORTED_MIN_ROUTED_ROWS {
            return Ok(None);
        }
        let (Some(gate), Some(up), Some(down)) = (
            self.gate.afq_inner(),
            self.up.afq_inner(),
            self.down.afq_inner(),
        ) else {
            return Ok(None);
        };
        if [&gate, &up, &down]
            .iter()
            .any(|layer| !afq_sorted_gather_supported(layer.group_size, layer.bits))
            || gate.bits != up.bits
            || gate.group_size != up.group_size
        {
            return Ok(None);
        }
        // Matches fused_glu_activation in quantized.metal.
        let act_idx = match forward.activation.fused {
            Some(GluActivationType::Silu) => 0,
            Some(GluActivationType::Gelu) => 1,
            Some(GluActivationType::GeluErf) => 2,
            Some(GluActivationType::Relu) => 3,
            _ => return Ok(None),
        };

        let routes = SortedRoutes::new(forward.topk_ids, top_k)?;
        let x_sorted = forward.xs_flat.index_select(&routes.token_idx, 0)?;
        let mid = afq_gather_qmm_rhs_sorted_gate_up(
            &x_sorted,
            &gate.w_q,
            &gate.scales,
            &gate.biases,
            &up.w_q,
            &up.scales,
            &up.biases,
            &routes.expert_ids,
            gate.group_size,
            gate.bits,
            act_idx,
        )?;
        let down_sorted = afq_gather_qmm_rhs_sorted(
            &mid,
            &down.w_q,
            &down.scales,
            &down.biases,
            &routes.expert_ids,
            down.group_size,
            down.bits,
        )?;
        let ys = routes.restore(&down_sorted)?.reshape((
            forward.shape.num_tokens,
            top_k,
            forward.shape.hidden_dim,
        ))?;
        topk_weight_reduce(&ys, forward.topk_weights, forward.original_dtype).map(Some)
    }
}
