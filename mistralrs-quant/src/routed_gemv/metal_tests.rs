use candle_core::{DType, Device, Result, Tensor};

use super::{metal_abi::MetalRoutedShape, test_support::*, RoutedWeights};

const DTYPES: [DType; 3] = [DType::BF16, DType::F16, DType::F32];
const AFQ_BITS: [usize; 5] = [2, 3, 4, 6, 8];
const RAGGED_WEIGHT_SHAPE: [usize; 3] = [5, 13, 384];
const RAGGED_GROUP: usize = 128;
const EXTRA_ROUTES: [[usize; 2]; 5] = [[1, 8], [3, 5], [7, 3], [4, 16], [5, 16]];
const BIAS_ROUTES: [[usize; 2]; 3] = [[2, 8], [5, 3], [7, 8]];

fn tolerance(dtype: DType) -> f32 {
    if dtype == DType::F32 {
        F32_TOL
    } else {
        BF16_TOL
    }
}

fn cases(rng: &mut Rng, dtype: DType, dev: &Device) -> Result<Vec<Case>> {
    let mut cases = vec![
        mx(rng, SHARED_WEIGHT_SHAPE, false, dev)?,
        mx(rng, RAGGED_WEIGHT_SHAPE, false, dev)?,
    ];
    for bits in AFQ_BITS {
        cases.push(afq(rng, SHARED_WEIGHT_SHAPE, bits, MX_GROUP, dtype, dev)?);
        cases.push(afq(
            rng,
            RAGGED_WEIGHT_SHAPE,
            bits,
            RAGGED_GROUP,
            dtype,
            dev,
        )?);
    }
    Ok(cases)
}

fn route_rows(
    x: &Tensor,
    routes: usize,
    input_routes: usize,
    topk: usize,
) -> Result<Vec<Vec<f32>>> {
    let rows = rows_of(x)?;
    Ok((0..routes)
        .map(|route| rows[route * input_routes / topk].clone())
        .collect())
}

#[test]
fn routes_sharing_experts_match_dequantized_reference() -> Result<()> {
    let dev = Device::new_metal(0)?;
    let mut rng = Rng(0x5a4ed);
    for dtype in DTYPES {
        for case in cases(&mut rng, dtype, &dev)? {
            let w = &case.weights;
            for [tokens, topk] in SHARED_ROUTES.into_iter().chain(EXTRA_ROUTES) {
                let ids = shared_ids(&mut rng, tokens * topk, w.experts);
                let indices = Tensor::from_vec(ids.clone(), (tokens, topk), &dev)?;
                for input_routes in [1, topk] {
                    let x = random(&mut rng, &[tokens, input_routes, w.k], dtype, &dev)?;
                    let name = format!(
                        "{:?} {dtype:?} k={} tokens={tokens} topk={topk} inputs={input_routes}",
                        w.codec, w.k
                    );
                    let shape = MetalRoutedShape {
                        tokens,
                        topk,
                        input_routes,
                        n: w.n,
                        k: w.k,
                    };
                    let Some(actual) = super::try_routed_gather(&x, &indices, w)? else {
                        assert!(!shape.shares_routes(), "{name}: declined shared routes");
                        continue;
                    };
                    assert!(shape.shares_routes(), "{name}: served past the thresholds");
                    assert_eq!(actual.dims(), [tokens, topk, w.n], "{name}");
                    let rows = route_rows(&x, ids.len(), input_routes, topk)?;
                    check(
                        &name,
                        &host(&actual)?,
                        &reference(&case, &rows, &ids, None).concat(),
                        tolerance(dtype),
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn routes_on_one_expert_and_repeats_in_a_row_match_reference() -> Result<()> {
    let dev = Device::new_metal(0)?;
    let mut rng = Rng(0x0e1d);
    let [experts, _, k] = SHARED_WEIGHT_SHAPE;
    for dtype in DTYPES {
        for case in cases(&mut rng, dtype, &dev)? {
            if case.weights.k != k {
                continue;
            }
            for [tokens, topk] in SHARED_ROUTES {
                let routes = tokens * topk;
                if routes > super::metal_abi::METAL_SHARED_MAX_ROUTES {
                    continue;
                }
                let mut repeated = shared_ids(&mut rng, routes, experts);
                for row in repeated.chunks_mut(topk) {
                    row[topk - 1] = row[0];
                }
                for ids in [vec![(experts - 1) as u32; routes], repeated] {
                    let indices = Tensor::from_vec(ids.clone(), (tokens, topk), &dev)?;
                    let x = random(&mut rng, &[tokens, 1, k], dtype, &dev)?;
                    let actual = super::try_routed_gather(&x, &indices, &case.weights)?
                        .expect("routed gather declined shared routes");
                    let rows = route_rows(&x, routes, 1, topk)?;
                    check(
                        &format!(
                            "{:?} {dtype:?} tokens={tokens} topk={topk} ids={ids:?}",
                            case.weights.codec
                        ),
                        &host(&actual)?,
                        &reference(&case, &rows, &ids, None).concat(),
                        tolerance(dtype),
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn shared_routes_add_expert_and_shared_bias() -> Result<()> {
    let dev = Device::new_metal(0)?;
    let mut rng = Rng(0xb1a5);
    let [experts, n, k] = SHARED_WEIGHT_SHAPE;
    for dtype in DTYPES {
        let cases = [
            mx(&mut rng, SHARED_WEIGHT_SHAPE, false, &dev)?,
            afq(&mut rng, SHARED_WEIGHT_SHAPE, 4, MX_GROUP, dtype, &dev)?,
        ];
        for case in cases {
            for per_expert in [true, false] {
                let rows = if per_expert { experts } else { 1 };
                let bias = random(&mut rng, &[rows, n], dtype, &dev)?;
                let expected_bias = host(&bias)?.repeat(experts / rows);
                let weights = RoutedWeights {
                    bias: Some(if per_expert { bias } else { bias.squeeze(0)? }),
                    ..case.weights.clone()
                };
                for [tokens, topk] in BIAS_ROUTES {
                    let ids = shared_ids(&mut rng, tokens * topk, experts);
                    let indices = Tensor::from_vec(ids.clone(), (tokens, topk), &dev)?;
                    let x = random(&mut rng, &[tokens, 1, k], dtype, &dev)?;
                    let actual = super::try_routed_gather(&x, &indices, &weights)?
                        .expect("routed gather declined biased shared routes");
                    let rows = route_rows(&x, ids.len(), 1, topk)?;
                    check(
                        &format!(
                            "{:?} {dtype:?} bias per expert={per_expert} tokens={tokens} topk={topk}",
                            weights.codec
                        ),
                        &host(&actual)?,
                        &reference(&case, &rows, &ids, Some(&expected_bias)).concat(),
                        tolerance(dtype),
                    );
                }
            }
        }
    }
    Ok(())
}
