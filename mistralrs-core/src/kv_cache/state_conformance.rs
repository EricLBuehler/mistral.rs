use super::{KvCache, NormalCache};
use candle_core::{DType, Device, Result, Tensor};

const WINDOW: usize = 4;
const INITIAL: usize = 2;
const PREFIX: &[f32] = &[1., 2., 3., 4., 5., 6.];
const DRAFT: &[f32] = &[7., 8., 9.];
const NEXT: &[f32] = &[21., 22.];

fn caches() -> [KvCache; 2] {
    [
        KvCache::new_normal(2, INITIAL + NormalCache::CACHE_GROW_SIZE, INITIAL),
        KvCache::new_rotating(2, WINDOW, INITIAL),
    ]
}

fn append(device: &Device, cache: &mut KvCache, tokens: &[f32]) -> Result<()> {
    let keys = Tensor::from_slice(tokens, (1, 1, tokens.len(), 1), device)?;
    cache.append(&keys, &keys.neg()?)?;
    Ok(())
}

fn check(cache: &KvCache, history: &[f32]) -> Result<()> {
    let start = if cache.is_rotating() {
        history.len().saturating_sub(WINDOW)
    } else {
        0
    };
    let retained = &history[start..];
    assert_eq!(cache.current_seq_len(), history.len());
    for (name, data, sign) in [("key", cache.k()?, 1.), ("value", cache.v()?, -1.)] {
        let data = data.expect("cache populated");
        assert_eq!(data.dims4()?, (1, 1, retained.len(), 1));
        let actual = data.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let expected = retained.iter().map(|x| sign * x).collect::<Vec<_>>();
        assert_eq!(
            actual,
            expected,
            "{name}, rotating={}, history={history:?}",
            cache.is_rotating()
        );
    }
    Ok(())
}

#[test]
fn chunking_and_reset_preserve_only_live_tokens() -> Result<()> {
    check_chunking(&Device::Cpu)
}

#[cfg(feature = "metal")]
#[test]
fn metal_chunking_and_reset_preserve_only_live_tokens() -> Result<()> {
    check_chunking(&Device::new_metal(0)?)
}

fn check_chunking(device: &Device) -> Result<()> {
    for mut cache in caches() {
        for width in 1..=PREFIX.len() {
            let mut seen = 0;
            for chunk in PREFIX.chunks(width) {
                append(device, &mut cache, chunk)?;
                seen += chunk.len();
                check(&cache, &PREFIX[..seen])?;
            }
            cache.reset();
            assert_eq!(cache.current_seq_len(), 0);
            assert!(cache.k()?.is_none() && cache.v()?.is_none());
            append(device, &mut cache, NEXT)?;
            check(&cache, NEXT)?;
            cache.reset();
        }
    }
    Ok(())
}

#[test]
fn speculative_rollback_keeps_accepted_tokens_across_window_boundaries() -> Result<()> {
    check_rollback(&Device::Cpu)
}

#[cfg(feature = "metal")]
#[test]
fn metal_speculative_rollback_keeps_accepted_tokens_across_window_boundaries() -> Result<()> {
    check_rollback(&Device::new_metal(0)?)
}

fn check_rollback(device: &Device) -> Result<()> {
    for prefix_len in [WINDOW - 1, WINDOW, PREFIX.len()] {
        let prefix = &PREFIX[..prefix_len];
        for accepted in 0..=DRAFT.len() {
            for mut cache in caches() {
                append(device, &mut cache, prefix)?;
                let snapshot = cache.snapshot()?;
                append(device, &mut cache, DRAFT)?;
                let post = cache.clone();
                cache.restore_after_speculative_append(
                    &snapshot,
                    Some(&post),
                    prefix_len + accepted,
                    0,
                    1,
                )?;
                let mut history = [prefix, &DRAFT[..accepted]].concat();
                check(&cache, &history)?;
                append(device, &mut cache, NEXT)?;
                history.extend_from_slice(NEXT);
                check(&cache, &history)?;
            }
        }
    }
    Ok(())
}
