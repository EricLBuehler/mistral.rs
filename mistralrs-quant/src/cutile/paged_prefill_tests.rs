use candle_core::{DType, Device, Result};

use crate::paged_prefill_reference::Geometry;
use crate::relative_attention::PagedKvLayout;

fn check(geometry: Geometry, sequences: &[(usize, usize)], seed: u64) -> Result<()> {
    crate::paged_prefill_reference::check(&Device::new_cuda(0)?, geometry, sequences, seed)
}

fn model(dtype: DType, window: Option<usize>) -> Geometry {
    Geometry {
        dtype,
        heads: 24,
        kv_heads: 8,
        head_dim: 128,
        block_size: 32,
        layout: PagedKvLayout::Standard,
        window,
        extent: 1024,
        sinks: true,
    }
}

#[test]
fn full_attention_matches_reference() -> Result<()> {
    for dtype in [DType::BF16, DType::F16] {
        check(model(dtype, None), &[(37, 0)], 1)?;
        check(model(dtype, None), &[(53, 96)], 2)?;
        check(model(dtype, None), &[(37, 0), (37, 96), (21, 1501)], 3)?;
    }
    Ok(())
}

#[test]
fn sliding_window_matches_reference() -> Result<()> {
    for dtype in [DType::BF16, DType::F16] {
        check(model(dtype, Some(1024)), &[(37, 0)], 4)?;
        check(
            model(dtype, Some(1024)),
            &[(45, 3000), (45, 64), (13, 999)],
            5,
        )?;
        check(model(dtype, Some(1024)), &[(1100, 517)], 6)?;
    }
    Ok(())
}

#[test]
fn plain_causal_attention_matches_reference() -> Result<()> {
    let plain = Geometry {
        extent: 0,
        sinks: false,
        ..model(DType::BF16, None)
    };
    check(plain, &[(33, 0), (33, 77)], 7)?;
    check(
        Geometry {
            window: Some(40),
            ..plain
        },
        &[(51, 0), (51, 333), (7, 64)],
        8,
    )
}

#[test]
fn other_head_groups_and_layouts_match_reference() -> Result<()> {
    let pairs = Geometry {
        dtype: DType::BF16,
        heads: 8,
        kv_heads: 4,
        head_dim: 64,
        block_size: 16,
        layout: PagedKvLayout::Hnd,
        window: Some(100),
        extent: 50,
        sinks: false,
    };
    check(pairs, &[(29, 0), (29, 211), (5, 48)], 9)?;
    let ungrouped = Geometry {
        dtype: DType::F16,
        heads: 4,
        kv_heads: 4,
        head_dim: 128,
        block_size: 32,
        layout: PagedKvLayout::Standard,
        window: None,
        extent: 0,
        sinks: true,
    };
    check(ungrouped, &[(19, 0), (19, 130)], 10)?;
    check(
        Geometry {
            extent: 300,
            block_size: 64,
            ..ungrouped
        },
        &[(67, 201)],
        11,
    )
}

#[test]
fn long_context_matches_reference() -> Result<()> {
    let long = Geometry {
        heads: 6,
        kv_heads: 2,
        ..model(DType::BF16, None)
    };
    check(long, &[(37, 8211), (37, 0)], 12)?;
    check(
        Geometry {
            window: Some(1024),
            ..long
        },
        &[(37, 8211)],
        13,
    )
}
