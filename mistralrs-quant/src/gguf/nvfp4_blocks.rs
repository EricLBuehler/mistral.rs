use candle_core::Result;
use float8::F8E4M3;
use rayon::prelude::*;

pub(super) const DTYPE: u32 = 40;
pub(super) const VALUES_PER_CODE_BYTE: usize = 2;
pub(super) const VALUES_PER_SCALE: usize = 16;
const BLOCK_VALUES: usize = 64;
const SCALES_PER_BLOCK: usize = BLOCK_VALUES / VALUES_PER_SCALE;
const CODE_BYTES_PER_BLOCK: usize = BLOCK_VALUES / VALUES_PER_CODE_BYTE;
const CODE_BYTES_PER_SCALE: usize = VALUES_PER_SCALE / VALUES_PER_CODE_BYTE;
const BLOCK_BYTES: usize = SCALES_PER_BLOCK + CODE_BYTES_PER_BLOCK;
const PARALLEL_MIN_BLOCKS: usize = 4096;
const LOW_NIBBLE: u8 = 0x0f;
const HIGH_NIBBLE: u8 = 0xf0;
const SIGN_BIT: u8 = 0x80;
const E4M3_NAN: u8 = 0x7f;

// GGML keeps values `j` and `j + 8` of a 16-value group in byte `j`; the native layout pairs neighbours.
pub(super) fn codes(blocks: &[u8]) -> Vec<u8> {
    let half = CODE_BYTES_PER_SCALE / 2;
    let mut codes = vec![0u8; blocks.len() / BLOCK_BYTES * CODE_BYTES_PER_BLOCK];
    codes
        .par_chunks_mut(CODE_BYTES_PER_BLOCK)
        .zip(blocks.par_chunks(BLOCK_BYTES))
        .with_min_len(PARALLEL_MIN_BLOCKS)
        .for_each(|(codes, block)| {
            let groups = block[SCALES_PER_BLOCK..].chunks(CODE_BYTES_PER_SCALE);
            for (codes, group) in codes.chunks_mut(CODE_BYTES_PER_SCALE).zip(groups) {
                for pair in 0..half {
                    let (first, second) = (group[2 * pair], group[2 * pair + 1]);
                    codes[pair] = (first & LOW_NIBBLE) | (second << 4);
                    codes[pair + half] = (first >> 4) | (second & HIGH_NIBBLE);
                }
            }
        });
    codes
}

// GGML reads 0x7f as zero and ignores the sign bit, and its halved scale cancels its doubled codes.
pub(super) fn scales(blocks: &[u8], name: &str) -> Result<Vec<F8E4M3>> {
    blocks
        .chunks(BLOCK_BYTES)
        .flat_map(|block| &block[..SCALES_PER_BLOCK])
        .map(|&scale| match scale & !SIGN_BIT {
            E4M3_NAN if scale == E4M3_NAN => Ok(F8E4M3::ZERO),
            E4M3_NAN => candle_core::bail!(
                "GGUF NVFP4 tensor `{name}` has block scale {scale:#04x}, which E4M3 cannot represent"
            ),
            bits => Ok(F8E4M3::from_bits(bits)),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device, Tensor};

    use super::*;
    use crate::{Nvfp4ActivationMode, Nvfp4Layer, Nvfp4LayerParts, QuantMethod};

    const GGML_CODE_VALUES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    const E2M1_VALUES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    const TEST_BLOCKS: usize = 5;

    fn ggml_ue4m3_to_f32(bits: u8) -> f32 {
        if bits == 0 || bits == 0x7f {
            return 0.0;
        }
        let (exp, man) = (i32::from((bits >> 3) & 0xf), f32::from(bits & 0x7));
        let raw = if exp == 0 {
            man * 2f32.powi(-9)
        } else {
            (1.0 + man / 8.0) * 2f32.powi(exp - 7)
        };
        raw * 0.5
    }

    fn ggml_dequantize_row(blocks: &[u8]) -> Vec<f32> {
        let mut values = vec![0f32; blocks.len() / BLOCK_BYTES * BLOCK_VALUES];
        for (block, out) in blocks
            .chunks(BLOCK_BYTES)
            .zip(values.chunks_mut(BLOCK_VALUES))
        {
            for sub in 0..4 {
                let scale = ggml_ue4m3_to_f32(block[sub]);
                for j in 0..8 {
                    let byte = block[4 + sub * 8 + j];
                    out[sub * 16 + j] = f32::from(GGML_CODE_VALUES[(byte & 0x0f) as usize]) * scale;
                    out[sub * 16 + j + 8] =
                        f32::from(GGML_CODE_VALUES[(byte >> 4) as usize]) * scale;
                }
            }
        }
        values
    }

    fn native_dequantize_row(codes: &[u8], scales: &[F8E4M3]) -> Vec<f32> {
        let e2m1 = |bits: u8| {
            let magnitude = E2M1_VALUES[(bits & 7) as usize];
            if bits & 8 != 0 {
                -magnitude
            } else {
                magnitude
            }
        };
        codes
            .chunks(CODE_BYTES_PER_SCALE)
            .zip(scales)
            .flat_map(|(codes, scale)| {
                let scale = scale.to_f32();
                codes
                    .iter()
                    .flat_map(move |byte| [e2m1(byte & 0x0f) * scale, e2m1(byte >> 4) * scale])
            })
            .collect()
    }

    fn patterned_blocks(scale_bytes: impl Fn(usize) -> u8) -> Vec<u8> {
        let mut blocks = Vec::with_capacity(TEST_BLOCKS * BLOCK_BYTES);
        for block in 0..TEST_BLOCKS {
            blocks.extend(
                (0..SCALES_PER_BLOCK).map(|sub| scale_bytes(block * SCALES_PER_BLOCK + sub)),
            );
            blocks
                .extend((0..CODE_BYTES_PER_BLOCK).map(|byte| (block * 97 + byte * 59 + 13) as u8));
        }
        blocks
    }

    #[test]
    fn transcoded_blocks_dequantize_like_ggml() -> Result<()> {
        let blocks = patterned_blocks(|index| (index * 7 + 1) as u8 & !SIGN_BIT & !0x40);
        let scales = scales(&blocks, "test")?;
        assert_eq!(scales.len(), TEST_BLOCKS * SCALES_PER_BLOCK);
        let native = native_dequantize_row(&codes(&blocks), &scales);
        assert_eq!(native, ggml_dequantize_row(&blocks));
        assert!(native.iter().any(|value| *value != 0.0));
        Ok(())
    }

    #[test]
    fn transcoded_parts_load_as_a_native_layer() -> Result<()> {
        let (experts, rows) = (2, TEST_BLOCKS);
        let blocks = [0x31, 0x3c]
            .into_iter()
            .flat_map(|scale| patterned_blocks(move |index| scale + (index % 5) as u8))
            .collect::<Vec<_>>();
        let global = [0.75f32, 1.5];
        let device = Device::Cpu;
        let layer = Nvfp4Layer::from_parts(Nvfp4LayerParts {
            weight: Tensor::from_vec(
                codes(&blocks),
                (experts, rows, CODE_BYTES_PER_BLOCK),
                &device,
            )?,
            scales: Tensor::from_vec(
                scales(&blocks, "test")?,
                (experts, rows, SCALES_PER_BLOCK),
                &device,
            )?,
            global_scales: Tensor::from_slice(&global, (experts, 1), &device)?
                .broadcast_as((experts, rows))?
                .contiguous()?,
            input_scale: None,
            activation: Nvfp4ActivationMode::None,
            bias: None,
            dtype: DType::F32,
        })?;
        let expected = ggml_dequantize_row(&blocks)
            .chunks(rows * BLOCK_VALUES)
            .zip(global)
            .flat_map(|(expert, global)| expert.iter().map(move |value| value * global))
            .collect::<Vec<_>>();
        let dequantized = layer.dequantize_w()?;
        assert_eq!(dequantized.dims(), [experts, rows, BLOCK_VALUES]);
        assert_eq!(dequantized.flatten_all()?.to_vec1::<f32>()?, expected);
        Ok(())
    }

    #[test]
    fn every_ggml_scale_byte_is_exact_or_rejected() {
        for bits in 0..=u8::MAX {
            let blocks = patterned_blocks(|_| bits);
            match scales(&blocks, "test") {
                Ok(scales) => {
                    let native = native_dequantize_row(&codes(&blocks), &scales);
                    assert_eq!(native, ggml_dequantize_row(&blocks), "scale {bits:#04x}");
                }
                Err(_) => assert_eq!(bits, 0xff),
            }
        }
    }
}
