use std::sync::Arc;

use candle_core::{Device, Result, Tensor};
use candle_nn::Linear;
use float8::F8E4M3;

use super::*;
use crate::{mxfp8::Mxfp8Linear, QuantMethodConfig, UnquantLinear};

const EXPERTS: usize = 2;
const FEATURES: usize = 32;

fn projection(values: [f32; EXPERTS], quantized: bool) -> Result<Arc<dyn QuantMethod>> {
    let device = &Device::Cpu;
    let weight = Tensor::from_vec(
        values
            .into_iter()
            .flat_map(|value| std::iter::repeat_n(value, FEATURES * FEATURES))
            .collect::<Vec<_>>(),
        (EXPERTS, FEATURES, FEATURES),
        device,
    )?;
    if quantized {
        let weight = Tensor::from_vec(
            weight
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .map(F8E4M3::from_f32)
                .collect::<Vec<_>>(),
            weight.shape(),
            device,
        )?;
        Ok(Arc::new(Mxfp8Linear::from_parts(
            weight,
            Tensor::full(127u8, (EXPERTS, FEATURES, 1), device)?,
            None,
            DType::F32,
        )?))
    } else {
        Ok(Arc::new(UnquantLinear::new(
            QuantMethodConfig::Unquantized(Linear::new(weight, None)),
        )?))
    }
}

#[test]
fn cpu_mxfp8_and_mixed_projections_use_canonical_routes() -> Result<()> {
    let device = &Device::Cpu;
    let mut values = vec![0f32; 2 * FEATURES];
    values[0] = 1.0;
    values[FEATURES] = 2.0;
    let xs = Tensor::from_vec(values, (2, FEATURES), device)?;
    let indices = Tensor::new(&[[0u32, 1], [1, 0]], device)?;
    let routing = Tensor::new(&[[0.25f32, 0.75], [0.75, 0.25]], device)?;
    for mask in [
        [true; 3],
        [true, false, false],
        [false, true, false],
        [false, false, true],
    ] {
        let gate = projection([1.0, 2.0], mask[0])?;
        let up = projection([3.0, 4.0], mask[1])?;
        let down = projection([1.0, 2.0], mask[2])?;
        let experts = RoutedExperts {
            gate: &*gate,
            up: &*up,
            down: &*down,
            num_experts: EXPERTS,
        };
        let result = experts.forward(
            RoutedInput {
                xs: &xs,
                indices: &indices,
                routing: &routing,
                output_dtype: DType::F32,
                lora: None,
            },
            RoutedActivation {
                fused: Some(GluActivationType::Relu),
                fallback: &candle_nn::Activation::Relu,
            },
        )?;
        assert_eq!(
            result.to_vec2::<f32>()?,
            vec![vec![408.0; FEATURES], vec![1632.0; FEATURES]]
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_gguf_biases_are_preserved_in_decode_and_prefill() -> Result<()> {
    use crate::GgufMatMul;
    use candle_core::quantized::{GgmlDType, QTensor};

    const HIDDEN: usize = 64;
    let device = Device::new_cuda(0)?;
    let projection = |biases: [f32; EXPERTS]| -> Result<Arc<dyn QuantMethod>> {
        let weights = Tensor::ones((EXPERTS, HIDDEN, HIDDEN), DType::F32, &Device::Cpu)?;
        let weights = QTensor::quantize_onto(&weights, GgmlDType::Q4_0, &device)?;
        let biases = biases
            .into_iter()
            .flat_map(|value| std::iter::repeat_n(value, HIDDEN))
            .collect::<Vec<_>>();
        Ok(Arc::new(GgufMatMul::new(QuantMethodConfig::Gguf {
            q_weight: Arc::new(weights),
            b: Some(Tensor::from_vec(biases, (EXPERTS, HIDDEN), &device)?),
        })?))
    };
    // These SiLU outputs and their Q8_1 block sums are exact, isolating bias handling.
    let gate = projection([32.0, 64.0])?;
    let up = projection([3.0, 4.0])?;
    let down = projection([5.0, 6.0])?;
    let experts = RoutedExperts {
        gate: &*gate,
        up: &*up,
        down: &*down,
        num_experts: EXPERTS,
    };
    let expected =
        0.25 * (HIDDEN as f32 * 32.0 * 3.0 + 5.0) + 0.75 * (HIDDEN as f32 * 64.0 * 4.0 + 6.0);
    for tokens in [1, GROUPED_PREFILL_MIN_TOKENS] {
        let xs = Tensor::zeros((tokens, HIDDEN), DType::F32, &device)?;
        let indices = Tensor::from_vec(
            (0..tokens * EXPERTS)
                .map(|i| (i % EXPERTS) as u32)
                .collect(),
            (tokens, EXPERTS),
            &device,
        )?;
        let routing = Tensor::from_vec(
            (0..tokens).flat_map(|_| [0.25f32, 0.75]).collect(),
            (tokens, EXPERTS),
            &device,
        )?;
        let result = experts.forward(
            RoutedInput {
                xs: &xs,
                indices: &indices,
                routing: &routing,
                output_dtype: DType::F32,
                lora: None,
            },
            RoutedActivation {
                fused: Some(GluActivationType::Silu),
                fallback: &candle_nn::Activation::Silu,
            },
        )?;
        let error = (result - f64::from(expected))?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(error < 0.02, "tokens={tokens}, max error {error}");
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_gguf_gather_serves_routes_sharing_experts() -> Result<()> {
    use crate::GgufMatMul;
    use candle_core::quantized::{GgmlDType, QTensor};

    const SHARED_EXPERTS: usize = 9;
    const ROWS: usize = 17;
    const COLUMNS: usize = 256;
    const ROUTES: [[usize; 2]; 7] = [[2, 8], [3, 3], [4, 8], [5, 1], [7, 8], [16, 8], [17, 8]];
    const TOLERANCE: f32 = 3e-2;
    // Same quantized operands as the one-token kernel, summed in a different order.
    const ALONE_TOLERANCE: f32 = 1e-3;
    let device = Device::new_cuda(0)?;
    for dtype in [GgmlDType::Q8_0, GgmlDType::Q4K] {
        let dense = Tensor::randn(0f32, 1.0, (SHARED_EXPERTS, ROWS, COLUMNS), &Device::Cpu)?;
        let weights = Arc::new(QTensor::quantize_onto(&dense, dtype, &device)?);
        let dense = weights.dequantize(&device)?;
        let layer = GgufMatMul::new(QuantMethodConfig::Gguf {
            q_weight: weights,
            b: None,
        })?;
        for [tokens, topk] in ROUTES {
            let indices = Tensor::rand(0f32, SHARED_EXPERTS as f32, (tokens, topk), &device)?
                .floor()?
                .to_dtype(DType::U32)?;
            for input_routes in [1, topk] {
                let xs = Tensor::randn(0f32, 1.0, (tokens, input_routes, COLUMNS), &device)?;
                let shared = layer.gather_forward(&xs, &indices)?;
                let reference = xs
                    .broadcast_as((tokens, topk, COLUMNS))?
                    .contiguous()?
                    .unsqueeze(2)?
                    .matmul(
                        &dense
                            .index_select(&indices.flatten_all()?, 0)?
                            .reshape((tokens, topk, ROWS, COLUMNS))?
                            .transpose(2, 3)?
                            .contiguous()?,
                    )?
                    .squeeze(2)?;
                let error = ((&shared - &reference)?
                    .sqr()?
                    .sum_all()?
                    .to_scalar::<f32>()?
                    / reference.sqr()?.sum_all()?.to_scalar::<f32>()?)
                .sqrt();
                assert!(
                    error < TOLERANCE,
                    "{dtype:?} tokens={tokens} topk={topk} inputs={input_routes}: {error}"
                );
                for token in 0..tokens {
                    let alone = layer.gather_forward(
                        &xs.narrow(0, token, 1)?.force_contiguous()?,
                        &indices.narrow(0, token, 1)?.force_contiguous()?,
                    )?;
                    let drift = (shared.narrow(0, token, 1)? - alone)?
                        .abs()?
                        .max_all()?
                        .to_scalar::<f32>()?;
                    assert!(
                        drift < ALONE_TOLERANCE,
                        "{dtype:?} tokens={tokens} topk={topk} token={token}: {drift}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_gguf_fused_decode_serves_routes_sharing_experts() -> Result<()> {
    use crate::GgufMatMul;
    use candle_core::quantized::{GgmlDType, QTensor};

    const SHARED_EXPERTS: usize = 5;
    const HIDDEN: usize = 64;
    const MID: usize = 96;
    const TOPK: usize = 3;
    const TOLERANCE: f32 = 1e-3;
    let device = Device::new_cuda(0)?;
    let projection = |rows: usize, columns: usize| -> Result<Arc<dyn QuantMethod>> {
        let weights = Tensor::randn(0f32, 0.2, (SHARED_EXPERTS, rows, columns), &Device::Cpu)?;
        Ok(Arc::new(GgufMatMul::new(QuantMethodConfig::Gguf {
            q_weight: Arc::new(QTensor::quantize_onto(&weights, GgmlDType::Q8_0, &device)?),
            b: None,
        })?))
    };
    let gate = projection(MID, HIDDEN)?;
    let up = projection(MID, HIDDEN)?;
    let down = projection(HIDDEN, MID)?;
    let experts = RoutedExperts {
        gate: &*gate,
        up: &*up,
        down: &*down,
        num_experts: SHARED_EXPERTS,
    };
    let run = |xs: &Tensor, indices: &Tensor, routing: &Tensor| {
        experts.forward(
            RoutedInput {
                xs,
                indices,
                routing,
                output_dtype: DType::F32,
                lora: None,
            },
            RoutedActivation {
                fused: Some(GluActivationType::Silu),
                fallback: &candle_nn::Activation::Silu,
            },
        )
    };
    for tokens in [2, 3, 5, 7, 16] {
        let xs = Tensor::randn(0f32, 1.0, (tokens, HIDDEN), &device)?;
        let indices = Tensor::rand(0f32, SHARED_EXPERTS as f32, (tokens, TOPK), &device)?
            .floor()?
            .to_dtype(DType::U32)?;
        let routing = Tensor::rand(0f32, 1.0, (tokens, TOPK), &device)?;
        let batched = run(&xs, &indices, &routing)?;
        for token in 0..tokens {
            let alone = run(
                &xs.narrow(0, token, 1)?.force_contiguous()?,
                &indices.narrow(0, token, 1)?.force_contiguous()?,
                &routing.narrow(0, token, 1)?.force_contiguous()?,
            )?;
            let drift = (batched.narrow(0, token, 1)? - &alone)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            let scale = alone.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(
                drift < TOLERANCE * scale.max(1.0),
                "tokens={tokens} token={token}: drift {drift} against {scale}"
            );
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn routed_stats_on_up_projection_disable_fusion() -> Result<()> {
    use crate::{AfqBits, AfqGroupSize, AfqLayer};

    let device = Device::new_cuda(0)?;
    let projection = || -> Result<Arc<dyn QuantMethod>> {
        Ok(Arc::new(AfqLayer::new(QuantMethodConfig::Afq {
            weight: Tensor::ones((EXPERTS, FEATURES, FEATURES), DType::F32, &device)?,
            bias: None,
            bits: AfqBits::Four,
            group_size: AfqGroupSize::Low,
        })?))
    };
    let gate = projection()?;
    let up = projection()?;
    let down = projection()?;
    up.begin_track_stats()?;
    let xs = Tensor::ones((1, FEATURES), DType::F32, &device)?;
    let indices = Tensor::new(&[[0u32, 1]], &device)?;
    let routing = Tensor::new(&[[0.5f32, 0.5]], &device)?;
    let experts = RoutedExperts {
        gate: &*gate,
        up: &*up,
        down: &*down,
        num_experts: EXPERTS,
    };
    experts.forward(
        RoutedInput {
            xs: &xs,
            indices: &indices,
            routing: &routing,
            output_dtype: DType::F32,
            lora: None,
        },
        RoutedActivation {
            fused: Some(GluActivationType::Silu),
            fallback: &candle_nn::Activation::Silu,
        },
    )?;
    assert_eq!(up.stats_snapshot(), Some((1, 2)));
    Ok(())
}

mod packed_lora {
    use std::{collections::HashMap, sync::atomic::AtomicUsize};

    use candle_core::quantized::{GgmlDType, QTensor};

    use super::*;
    use crate::{
        load_dynamic_lora_weights, softcap_swiglu, with_lora_execution, GateUpLayout, GgufMatMul,
        IsqPlanParams, IsqRequest, IsqType, LoraConfig, LoraExecution, LoraExpertProjectionNames,
        LoraExpertSiteHandle, LoraExpertSiteSpec, LoraGateUpOrder, LoraLayerRegistry, LoraSiteKey,
        LoraSlotId, QuantizeOntoGuard, QuantizedSerde, Shard, ShardedSafeTensors,
    };

    const EXPERTS: usize = 3;
    const HIDDEN: usize = 32;
    const MID: usize = 32;
    const RANK: usize = 2;
    const ALPHA: f32 = 4.0;
    const SCALE: f32 = 2.0;
    const TOKENS: usize = 3;
    const TOPK: usize = 2;
    const GATE_CAP: f32 = 2.5;
    const UP_CAP: f32 = 3.5;
    const SLOT: LoraSlotId = 1;
    const SITE: &str = "model.language_model.layers.0.mlp.experts";
    const EXACT_TOLERANCE: f32 = 1e-5;
    // BF16 activations against an F32 reference.
    const NARROW_TOLERANCE: f32 = 5e-2;
    const LAYOUTS: [GateUpLayout; 2] = [GateUpLayout::Split, GateUpLayout::Interleaved];

    // F32 expert weights that answer BF16 activations in F32, as the CUDA GGUF gather kernels do.
    #[derive(Debug)]
    struct WideningLinear(UnquantLinear);

    impl QuantizedSerde for WideningLinear {
        fn name(&self) -> &'static str {
            "widening"
        }
    }

    impl QuantMethod for WideningLinear {
        fn new(method: QuantMethodConfig) -> Result<Self> {
            UnquantLinear::new(method).map(Self)
        }

        fn dequantize_w(&self) -> Result<Tensor> {
            self.0.dequantize_w()
        }

        fn forward_raw(&self, input: &Tensor) -> Result<Tensor> {
            self.0.forward_raw(&input.to_dtype(DType::F32)?)
        }

        fn gather_forward_raw(&self, input: &Tensor, indices: &Tensor) -> Result<Tensor> {
            self.0
                .gather_forward_raw(&input.to_dtype(DType::F32)?, indices)
        }

        fn quantized_act_type(&self) -> Option<DType> {
            None
        }

        fn dtype_and_device(&self) -> (DType, Device) {
            self.0.dtype_and_device()
        }

        fn plan_isq(&self, _request: &IsqRequest) -> Result<IsqPlanParams> {
            candle_core::bail!("widening layer cannot be quantized")
        }

        fn add_delta_w(&self, _delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
            candle_core::bail!("widening layer cannot apply static deltas")
        }

        fn apply_isq(
            self: Arc<Self>,
            _dtype: Option<IsqType>,
            _device: Device,
            _n_quantized: &AtomicUsize,
            _imatrix_weight: Option<Vec<f32>>,
            _guard: QuantizeOntoGuard,
        ) -> Result<Arc<dyn QuantMethod>> {
            Ok(self)
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum Storage {
        // F32 weights and activations
        Dense,
        // Q8_0 weights with BF16 activations
        Quantized,
        // F32 projection outputs with BF16 activations
        Widened,
    }

    const STORAGES: [Storage; 3] = [Storage::Dense, Storage::Quantized, Storage::Widened];

    impl Storage {
        fn activation_dtype(self) -> DType {
            match self {
                Self::Dense => DType::F32,
                Self::Quantized | Self::Widened => DType::BF16,
            }
        }

        fn tolerance(self) -> f32 {
            match self {
                Self::Dense => EXACT_TOLERANCE,
                Self::Quantized | Self::Widened => NARROW_TOLERANCE,
            }
        }

        // The values the projection actually applies.
        fn stored(self, weight: Tensor) -> Result<Tensor> {
            match self {
                Self::Dense | Self::Widened => Ok(weight),
                Self::Quantized => {
                    QTensor::quantize(&weight, GgmlDType::Q8_0)?.dequantize(&Device::Cpu)
                }
            }
        }

        fn linear(self, weight: Tensor) -> Result<Arc<dyn QuantMethod>> {
            Ok(match self {
                Self::Dense => Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
                    Linear::new(weight, None),
                ))?),
                Self::Widened => Arc::new(WideningLinear::new(QuantMethodConfig::Unquantized(
                    Linear::new(weight, None),
                ))?),
                Self::Quantized => Arc::new(GgufMatMul::new(QuantMethodConfig::Gguf {
                    q_weight: Arc::new(QTensor::quantize(&weight, GgmlDType::Q8_0)?),
                    b: None,
                })?),
            })
        }
    }

    struct Fixture {
        storage: Storage,
        // transformers layout: [experts, 2 * mid, hidden] with all gate rows first
        gate_up: Tensor,
        down: Tensor,
        adapter: HashMap<String, Tensor>,
        xs: Tensor,
        indices: Tensor,
    }

    fn fixture(storage: Storage, zero_b: bool) -> Result<Fixture> {
        let device = &Device::Cpu;
        let factor = |rows: usize, cols: usize, zero: bool| {
            if zero {
                Tensor::zeros((rows, cols), DType::F32, device)
            } else {
                Tensor::randn(0f32, 1f32, (rows, cols), device)
            }
        };
        let adapter = HashMap::from([
            (
                format!("base_model.model.{SITE}.base_layer.lora_A.weight"),
                factor(EXPERTS * RANK, HIDDEN, false)?,
            ),
            (
                format!("base_model.model.{SITE}.base_layer.lora_B.weight"),
                factor(2 * MID, EXPERTS * RANK, zero_b)?,
            ),
            (
                format!("base_model.model.{SITE}.lora_A.weight"),
                factor(EXPERTS * RANK, MID, false)?,
            ),
            (
                format!("base_model.model.{SITE}.lora_B.weight"),
                factor(HIDDEN, EXPERTS * RANK, zero_b)?,
            ),
        ]);
        Ok(Fixture {
            storage,
            gate_up: storage.stored(Tensor::randn(
                0f32,
                1f32,
                (EXPERTS, 2 * MID, HIDDEN),
                device,
            )?)?,
            down: storage.stored(Tensor::randn(0f32, 1f32, (EXPERTS, HIDDEN, MID), device)?)?,
            adapter,
            xs: Tensor::randn(0f32, 1f32, (TOKENS, HIDDEN), device)?
                .to_dtype(storage.activation_dtype())?,
            indices: Tensor::new(&[[0u32, 2], [1, 0], [2, 1]], device)?,
        })
    }

    // PEFT ParamWrapper: delta[e] = scale * sum_r outer(B[:, r * experts + e], A[e * rank + r]).
    fn peft_delta(a: &Tensor, b: &Tensor) -> Result<Tensor> {
        let (a, b) = (a.to_vec2::<f32>()?, b.to_vec2::<f32>()?);
        let (outputs, inputs) = (b.len(), a[0].len());
        let mut delta = vec![0f32; EXPERTS * outputs * inputs];
        for expert in 0..EXPERTS {
            for rank in 0..RANK {
                for output in 0..outputs {
                    for input in 0..inputs {
                        delta[(expert * outputs + output) * inputs + input] += SCALE
                            * b[output][rank * EXPERTS + expert]
                            * a[expert * RANK + rank][input];
                    }
                }
            }
        }
        Tensor::from_vec(delta, (EXPERTS, outputs, inputs), &Device::Cpu)
    }

    fn dense(fixture: &Fixture, gate_up: &Tensor, down: &Tensor) -> Result<Tensor> {
        let ids = fixture.indices.flatten_all()?;
        let xs = fixture
            .xs
            .to_dtype(DType::F32)?
            .unsqueeze(1)?
            .broadcast_as((TOKENS, TOPK, HIDDEN))?
            .reshape((TOKENS * TOPK, HIDDEN, 1))?;
        let gate_up = gate_up.index_select(&ids, 0)?.matmul(&xs)?.squeeze(2)?;
        let activated = softcap_swiglu(&gate_up, GATE_CAP, UP_CAP, GateUpLayout::Split)?;
        down.index_select(&ids, 0)?
            .matmul(&activated.unsqueeze(2)?)?
            .reshape((TOKENS, TOPK, HIDDEN))
    }

    fn interleave(gate_up: &Tensor) -> Result<Tensor> {
        Tensor::stack(
            &[gate_up.narrow(1, 0, MID)?, gate_up.narrow(1, MID, MID)?],
            2,
        )?
        .reshape((EXPERTS, 2 * MID, HIDDEN))
    }

    fn execution(
        fixture: &Fixture,
        layout: GateUpLayout,
        slots: Vec<Option<LoraSlotId>>,
    ) -> Result<(Arc<LoraExecution>, Arc<LoraExpertSiteHandle>)> {
        let dtype = fixture.storage.activation_dtype();
        let registry = LoraLayerRegistry::new();
        let site = registry.register_expert(
            LoraSiteKey::new(SITE),
            LoraExpertSiteSpec::new(
                EXPERTS,
                HIDDEN,
                MID,
                LoraExpertProjectionNames::new("gate_proj", "up_proj", "down_proj"),
                Shard::default(),
                Shard::default(),
            )?
            .with_gate_up_order(match layout {
                GateUpLayout::Split => LoraGateUpOrder::Concatenated,
                GateUpLayout::Interleaved => LoraGateUpOrder::Interleaved,
            })
            .with_adapter_gate_up_order(LoraGateUpOrder::Concatenated),
            dtype,
            Device::Cpu,
        )?;
        registry.finalize()?;
        let config: LoraConfig = serde_json::from_value(serde_json::json!({
            "r": RANK,
            "lora_alpha": ALPHA,
            "target_parameters": ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
        }))
        .map_err(candle_core::Error::wrap)?;
        let weights = ShardedSafeTensors::wrap(fixture.adapter.clone(), dtype, Device::Cpu);
        let loaded = load_dynamic_lora_weights(&registry, &config, &weights)?;
        let mut execution = LoraExecution::new(registry.runtime_id(), slots);
        for (site, weights) in loaded.experts {
            execution.insert_expert(&site, SLOT, weights)?;
        }
        Ok((Arc::new(execution), site))
    }

    fn routed(
        fixture: &Fixture,
        layout: GateUpLayout,
        slots: Option<Vec<Option<LoraSlotId>>>,
    ) -> Result<Tensor> {
        let gate_up = fixture.storage.linear(match layout {
            GateUpLayout::Split => fixture.gate_up.clone(),
            GateUpLayout::Interleaved => interleave(&fixture.gate_up)?,
        })?;
        let down = fixture.storage.linear(fixture.down.clone())?;
        let run = |lora: Option<&LoraExpertExecution>| {
            RoutedPackedExperts {
                gate_up: &*gate_up,
                down: &*down,
                num_experts: EXPERTS,
                layout,
                lora,
            }
            .forward(&fixture.xs, &fixture.indices, &|gate_up, layout| {
                softcap_swiglu(gate_up, GATE_CAP, UP_CAP, layout)
            })?
            .to_dtype(DType::F32)
        };
        let Some(slots) = slots else {
            return run(None);
        };
        let (execution, site) = execution(fixture, layout, slots)?;
        with_lora_execution(Some(execution), || {
            let lora = LoraExpertExecution::current(&site)?.expect("active expert adapter");
            run(Some(&lora))
        })
    }

    fn relative_error(actual: &Tensor, expected: &Tensor) -> Result<f32> {
        let error = (actual - expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
        Ok(error / expected.abs()?.max_all()?.to_scalar::<f32>()?)
    }

    #[test]
    fn peft_adapter_matches_merged_dense_weights_per_row() -> Result<()> {
        for storage in STORAGES {
            let fixture = fixture(storage, false)?;
            let key = |suffix: &str| &fixture.adapter[&format!("base_model.model.{SITE}.{suffix}")];
            let merged_gate_up = (&fixture.gate_up
                + peft_delta(
                    key("base_layer.lora_A.weight"),
                    key("base_layer.lora_B.weight"),
                )?)?;
            let merged_down =
                (&fixture.down + peft_delta(key("lora_A.weight"), key("lora_B.weight"))?)?;
            let base = dense(&fixture, &fixture.gate_up, &fixture.down)?;
            let merged = dense(&fixture, &merged_gate_up, &merged_down)?;
            assert!(relative_error(&base, &merged)? > 10.0 * storage.tolerance());
            // The middle row runs without an adapter and must keep the base weights.
            let expected = Tensor::cat(
                &[
                    merged.narrow(0, 0, 1)?,
                    base.narrow(0, 1, 1)?,
                    merged.narrow(0, 2, 1)?,
                ],
                0,
            )?;
            for layout in LAYOUTS {
                let output = routed(&fixture, layout, Some(vec![Some(SLOT), None, Some(SLOT)]))?;
                let error = relative_error(&output, &expected)?;
                assert!(
                    error < storage.tolerance(),
                    "{storage:?} {layout:?}: relative error {error}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn zero_delta_adapter_reproduces_base_output_exactly() -> Result<()> {
        for storage in STORAGES {
            let fixture = fixture(storage, true)?;
            for layout in LAYOUTS {
                let base = routed(&fixture, layout, None)?;
                let adapted = routed(&fixture, layout, Some(vec![Some(SLOT); TOKENS]))?;
                assert_eq!(
                    base.flatten_all()?.to_vec1::<f32>()?,
                    adapted.flatten_all()?.to_vec1::<f32>()?,
                    "{storage:?} {layout:?}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn gguf_gather_preserves_bf16_on_strided_input() -> Result<()> {
        let fixture = fixture(Storage::Quantized, true)?;
        let gate_up = fixture.storage.linear(fixture.gate_up)?;
        // Strided rows bypass the packed ARM kernel.
        let rows = fixture.xs.t()?.contiguous()?;
        let xs = rows.t()?.unsqueeze(1)?;
        assert!(!xs.is_contiguous());
        let output = gate_up.gather_forward(&xs, &fixture.indices)?;
        assert_eq!(output.dtype(), DType::BF16);
        let reference = rows.to_dtype(DType::F32)?.t()?.unsqueeze(1)?;
        let expected = gate_up.gather_forward(&reference, &fixture.indices)?;
        assert!(relative_error(&output.to_dtype(DType::F32)?, &expected)? < NARROW_TOLERANCE);
        Ok(())
    }

    #[test]
    fn widened_projections_answer_past_the_activation_dtype() -> Result<()> {
        let fixture = fixture(Storage::Widened, true)?;
        let gate_up = Storage::Widened.linear(fixture.gate_up.clone())?;
        let output = gate_up.gather_forward(&fixture.xs.unsqueeze(1)?, &fixture.indices)?;
        assert_ne!(output.dtype(), fixture.xs.dtype());
        Ok(())
    }
}
