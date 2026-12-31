use crate::pipeline::{
    text_models_inputs_processor::FlashParams, ModelForwardContext, NormalModel,
};
use candle_core::{Device, Result, Tensor};

fn run(model: &dyn NormalModel, rows: &[&[u32]], prompt_len: usize) -> Result<Tensor> {
    let batch = rows.len();
    let input = Tensor::new(rows.to_vec(), model.device())?;
    let steps = rows[0].len() - prompt_len;
    let flash = FlashParams::empty(true);
    let mut logits = Vec::new();
    let mut offset = 0;
    for len in std::iter::once(prompt_len).chain(std::iter::repeat_n(1, steps)) {
        let offsets = vec![offset; batch];
        let contexts = vec![(0, len); batch];
        let positions = vec![offset + len; batch];
        let mut ctx = ModelForwardContext::new(&offsets, &contexts, &positions, None, &flash);
        let tokens = input.narrow(1, offset, len)?.contiguous()?;
        logits.push(model.forward(&tokens, &mut ctx)?);
        offset += len;
    }
    Tensor::cat(&logits, 1)?.to_device(&Device::Cpu)
}

pub(super) fn check<M: NormalModel>(
    fresh: impl Fn() -> Result<M>,
    rows: [&[u32]; 3],
    prompt_len: usize,
    tolerance: f32,
) -> Result<()> {
    let width = rows[0].len();
    assert!(prompt_len > 0 && prompt_len < width);
    assert!(rows.iter().all(|row| row.len() == width));
    let singles = rows
        .iter()
        .map(|row| run(&fresh()?, &[*row], prompt_len)?.squeeze(0))
        .collect::<Result<Vec<_>>>()?;

    for order in [[0, 1, 2], [2, 0, 1], [0, 2, 0], [0, 1, 0]] {
        let batch = order.map(|i| rows[i]);
        let actual = run(&fresh()?, &batch, prompt_len)?;
        let expected = Tensor::stack(&order.map(|i| &singles[i]), 0)?;
        assert_eq!(actual.dims3()?.1, width);
        compare(&actual, &expected, tolerance, &format!("order {order:?}"))?;
    }
    Ok(())
}

fn compare(actual: &Tensor, expected: &Tensor, tolerance: f32, case: &str) -> Result<()> {
    assert_eq!(actual.dims(), expected.dims());
    let (_, tokens, vocab) = actual.dims3()?;
    let errors = (actual - expected)?
        .abs()?
        .flatten_all()?
        .to_vec1::<f32>()?;
    for (i, error) in errors.into_iter().enumerate() {
        assert!(
            error <= tolerance,
            "{case}, row {}, token {}, vocab {}, error {error}",
            i / vocab / tokens,
            i / vocab % tokens,
            i % vocab
        );
    }
    Ok(())
}

pub(super) fn check_padded<M: NormalModel>(
    fresh: impl Fn() -> Result<M>,
    rows: &[&[u32]],
    pad: u32,
    tolerance: f32,
) -> Result<()> {
    let width = rows.iter().map(|row| row.len()).max().unwrap();
    let padded = rows
        .iter()
        .map(|row| {
            let mut tokens = row.to_vec();
            tokens.resize(width, pad);
            tokens
        })
        .collect::<Vec<_>>();
    let batch = padded.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let actual = run(&fresh()?, &batch, width)?;
    for (i, row) in rows.iter().enumerate() {
        let expected = run(&fresh()?, &[*row], row.len())?;
        let valid = actual.narrow(0, i, 1)?.narrow(1, 0, row.len())?;
        compare(
            &valid,
            &expected,
            tolerance,
            &format!("padded row {i}, pad {pad}"),
        )?;
    }
    Ok(())
}
