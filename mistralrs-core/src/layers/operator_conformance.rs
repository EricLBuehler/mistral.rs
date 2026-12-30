use super::{RmsNorm, RotaryEmbedding};
use candle_core::{DType, Device, Result, Tensor, D};
use candle_nn::Module;
use mistralrs_quant::{softcap_swiglu, GateUpLayout};

const WIDTH: usize = 16;
const LENGTH: usize = 5;
const OFFSET: usize = 7;
const BASE: f32 = 10_000.;
const EPS: f64 = 1e-6;
const TOLERANCE: f32 = 3e-6;
const GATE_CAP: f32 = 2.;
const UP_CAP: f32 = 3.;

fn inputs(device: &Device) -> Result<Tensor> {
    let data = (0..2 * LENGTH * WIDTH)
        .map(|i| (i as f32).sin())
        .collect::<Vec<_>>();
    Tensor::from_vec(data, (2, LENGTH, WIDTH), device)
}

fn close(a: &Tensor, b: &Tensor, case: &str) -> Result<()> {
    assert_eq!(a.dims(), b.dims(), "{case}");
    for (i, error) in (a - b)?
        .abs()?
        .flatten_all()?
        .to_vec1::<f32>()?
        .iter()
        .enumerate()
    {
        assert!(*error <= TOLERANCE, "{case}, element {i}, error {error}");
    }
    Ok(())
}

#[test]
fn rms_norm_preserves_direction_and_combines_residuals() -> Result<()> {
    check_rms_norm(&Device::Cpu)
}

#[cfg(feature = "metal")]
#[test]
fn metal_rms_norm_preserves_direction_and_combines_residuals() -> Result<()> {
    check_rms_norm(&Device::new_metal(0)?)
}

fn check_rms_norm(device: &Device) -> Result<()> {
    let x = inputs(device)?.transpose(0, 1)?;
    let norm = RmsNorm::from_w(Tensor::ones(WIDTH, DType::F32, x.device())?, EPS)?;
    let y = norm.forward(&x)?;
    let rms = (x.sqr()?.mean_keepdim(D::Minus1)? + EPS)?.sqrt()?;
    close(&y.broadcast_mul(&rms)?, &x, "direction")?;
    close(&norm.forward(&x.neg()?)?, &y.neg()?, "odd symmetry")?;
    let residual = x.cos()?;
    for r in [residual, x.neg()?] {
        let (sum, actual) = norm.forward_add_rms_norm(&x, &r)?;
        let expected = (&x + &r)?;
        close(&sum, &expected, "residual")?;
        close(&actual, &norm.forward(&expected)?, "add then normalize")?;
    }
    Ok(())
}

#[test]
fn rotary_preserves_norms_and_relative_positions() -> Result<()> {
    check_rotary(&Device::Cpu)
}

#[cfg(feature = "metal")]
#[test]
fn metal_rotary_preserves_norms_and_relative_positions() -> Result<()> {
    check_rotary(&Device::new_metal(0)?)
}

fn check_rotary(device: &Device) -> Result<()> {
    let q = inputs(device)?.unsqueeze(0)?;
    let k = q.cos()?;
    for neox in [false, true] {
        let rope =
            RotaryEmbedding::new(BASE, WIDTH, LENGTH + OFFSET, q.device(), neox, DType::F32)?;
        let rotate = |offset| {
            rope.forward(
                &q,
                &k,
                &crate::pipeline::text_positions_tensor(&[offset], LENGTH, q.device())?,
            )
        };
        let (a, b) = rotate(0)?;
        let (c, d) = rotate(OFFSET)?;
        close(&a.narrow(2, 0, 1)?, &q.narrow(2, 0, 1)?, "position zero")?;
        close(&c.sqr()?.sum(D::Minus1)?, &q.sqr()?.sum(D::Minus1)?, "norm")?;
        let scores = a.matmul(&b.t()?)?;
        close(&scores, &c.matmul(&d.t()?)?, "common shift")?;
        assert!((&c - &q)?.abs()?.max_all()?.to_scalar::<f32>()? > TOLERANCE);
    }
    Ok(())
}

#[test]
fn softcap_swiglu_agrees_across_layouts_and_is_odd_in_up() -> Result<()> {
    check_swiglu(&Device::Cpu)
}

#[cfg(feature = "metal")]
#[test]
fn metal_softcap_swiglu_agrees_across_layouts_and_is_odd_in_up() -> Result<()> {
    check_swiglu(&Device::new_metal(0)?)
}

fn check_swiglu(device: &Device) -> Result<()> {
    let gate = inputs(device)?;
    let up = gate.cos()?;
    let split = |u: &Tensor| {
        softcap_swiglu(
            &Tensor::cat(&[&gate, u], D::Minus1)?,
            GATE_CAP,
            UP_CAP,
            GateUpLayout::Split,
        )
    };
    let pairs = Tensor::stack(&[&gate, &up], D::Minus1)?.flatten_from(2)?;
    let actual = softcap_swiglu(&pairs, GATE_CAP, UP_CAP, GateUpLayout::Interleaved)?;
    close(&actual, &split(&up)?, "layout")?;
    close(&actual.neg()?, &split(&up.neg()?)?, "up sign")
}
