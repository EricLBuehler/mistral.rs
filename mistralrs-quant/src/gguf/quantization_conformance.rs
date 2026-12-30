use super::*;

const ROWS: usize = 4;
// Q5_1 dot products require an even block count on each input shard.
const BLOCKS: usize = 4;
const TOLERANCE: f32 = 1e-3;
const PREFIX: &str = "projection";

fn check(device: &Device, dtype: GgmlDType, ty: IsqType) -> Result<()> {
    let width = BLOCKS * dtype.block_size();
    let values = (0..ROWS * width)
        .map(|i| (i as f32).sin())
        .collect::<Vec<_>>();
    let weights = Tensor::from_vec(values, (ROWS, width), &Device::Cpu)?;
    let packed = QTensor::quantize(&weights, dtype)?;
    let bytes = packed.data()?.into_owned();
    let expected = packed.dequantize(&Device::Cpu)?;
    let layer = GgufMatMul::from_qtensor(packed, None);
    let mut tensors = crate::uqff_version_tensors();
    tensors.extend(layer.serialize_uqff(PREFIX, ty)?);
    let dir = tempfile::tempdir().map_err(candle_core::Error::wrap)?;
    let file = dir.path().join("projection.uqff");
    safetensors::serialize_to_file(tensors.iter().map(|t| (t.name(), t)), None, &file)
        .map_err(candle_core::Error::wrap)?;
    let reader = UqffReader::open(&[file])?;
    assert_eq!(GgufMatMul::isq_type_from_uqff(&reader, PREFIX)?, ty);
    assert_eq!(reader.load_raw_u8(&format!("{PREFIX}.weight"))?, bytes);
    assert_eq!(
        reader.load_u32_vec(&format!("{PREFIX}.weight.shape"))?,
        weights.dims()
    );
    let half = |dim| Shard::Simple {
        dim,
        rank: 1,
        world_size: 2,
    };
    for (shard, slice) in [
        (Shard::default(), expected.clone()),
        (half(0), expected.narrow(0, ROWS / 2, ROWS / 2)?),
        (half(1), expected.narrow(1, width / 2, width / 2)?),
    ] {
        let restored = reader.load_linear(PREFIX, device, shard)?.unwrap();
        let identity = Tensor::eye(slice.dim(1)?, DType::F32, &Device::Cpu)?;
        let output = restored.forward_raw(&identity.to_device(device)?)?;
        assert!(output.device().same_device(device));
        let actual = output.to_device(&Device::Cpu)?;
        let reference = slice.t()?;
        assert_eq!(actual.dims(), reference.dims());
        for (index, error) in (&actual - &reference)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .enumerate()
        {
            assert!(
                error <= TOLERANCE,
                "{dtype:?}, shard {shard:?}, element {index}, error {error}"
            );
        }
        if device.is_cpu() && slice.dims() == weights.dims() {
            assert_eq!(
                actual.to_vec2::<f32>()?,
                layer.forward_raw(&identity)?.to_vec2::<f32>()?
            );
        }
    }
    Ok(())
}

#[test]
fn uqff_roundtrip_and_shards_match_dequantized_columns() -> Result<()> {
    check_formats(&Device::Cpu)
}

#[cfg(feature = "metal")]
#[test]
fn metal_uqff_roundtrip_and_shards_match_dequantized_columns() -> Result<()> {
    check_formats(&Device::new_metal(0)?)
}

fn check_formats(device: &Device) -> Result<()> {
    for (dtype, ty) in [
        (GgmlDType::Q4_0, IsqType::Q4_0),
        (GgmlDType::Q5_1, IsqType::Q5_1),
        (GgmlDType::Q8_0, IsqType::Q8_0),
        (GgmlDType::Q4K, IsqType::Q4K),
        (GgmlDType::Q6K, IsqType::Q6K),
    ] {
        check(device, dtype, ty)?;
    }
    Ok(())
}
