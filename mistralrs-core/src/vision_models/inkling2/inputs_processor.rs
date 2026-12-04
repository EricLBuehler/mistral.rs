#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::{any::Any, ops::Range, sync::Arc};

use candle_core::{Device, Result, Tensor};
use image::DynamicImage;
use tokenizers::Tokenizer;

use crate::{
    device_map::DeviceMapper,
    paged_attention::block_hash::MultimodalKind,
    pipeline::{
        text_models_inputs_processor::{
            self, get_completion_input, get_prompt_input, PagedAttentionMeta,
        },
        InputProcessorOutput, InputsProcessor, InputsProcessorType, InputsProcessorValidationError,
        MessagesAction, Processor,
    },
    sequence::{build_mm_features_from_ranges, Sequence},
    vision_models::{
        image_processor::{ImagePreProcessor, PreprocessedImages},
        preprocessor_config::PreProcessorConfig,
        ModelInputs,
    },
};

use super::{
    config::{Config, VisionConfig},
    Inkling2SpecificArgs,
};

// Transparent pixels are composited onto a checkerboard so the model can tell them from a solid fill.
const CHECKER_CELL: u32 = 8;
const CHECKER_LIGHT: u32 = 204;
const CHECKER_DARK: u32 = 153;
// Padding sits just below black on the 0-255 scale.
const PAD_VALUE: f32 = -1.0;
const CHANNELS: usize = 3;

#[derive(Clone)]
pub struct Inkling2ImageProcessor {
    // None without a vision tower
    token_patch_size: Option<usize>,
    image_token_id: u32,
}

pub struct Inkling2Processor {
    inner: Inkling2ImageProcessor,
}

// Pixel patches and the (rows, cols) token grid of each image.
type SelectedImages = (Tensor, Vec<(usize, usize)>);

impl Inkling2Processor {
    pub fn new(config: &Config) -> Self {
        Self {
            inner: Inkling2ImageProcessor {
                token_patch_size: config
                    .vision_config
                    .as_ref()
                    .map(VisionConfig::token_patch_size),
                image_token_id: config.image_token_id as u32,
            },
        }
    }
}

impl Processor for Inkling2Processor {
    fn inputs_processor(&self) -> Arc<dyn InputsProcessor> {
        Arc::new(self.inner.clone())
    }

    fn get_special_tokens(&self) -> &[&'static str] {
        &[]
    }

    fn template_action(&self) -> MessagesAction {
        MessagesAction::Keep
    }
}

struct PreprocessedForSeq {
    // [tokens, token_patch, token_patch, channels]
    pixel_values: Tensor,
    // (rows, cols) per image, in language model tokens
    grids: Vec<(usize, usize)>,
}

fn composite_rgb(image: &DynamicImage) -> image::RgbImage {
    if !image.color().has_alpha() {
        return image.to_rgb8();
    }
    let rgba = image.to_rgba8();
    image::RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
        let pixel = rgba.get_pixel(x, y).0;
        let alpha = pixel[3] as u32;
        let background = if (x / CHECKER_CELL + y / CHECKER_CELL).is_multiple_of(2) {
            CHECKER_LIGHT
        } else {
            CHECKER_DARK
        };
        let blend =
            |channel: u8| ((channel as u32 * alpha + background * (255 - alpha) + 127) / 255) as u8;
        image::Rgb([blend(pixel[0]), blend(pixel[1]), blend(pixel[2])])
    })
}

// Token ranges of each image given how many placeholder tokens it owns.
fn image_token_ranges(
    ids: &[u32],
    image_token_id: u32,
    tokens_per_image: &[usize],
) -> Option<Vec<(usize, usize)>> {
    let mut ranges = Vec::with_capacity(tokens_per_image.len());
    let mut cursor = 0;
    for &count in tokens_per_image {
        let start = cursor + ids[cursor..].iter().position(|&id| id == image_token_id)?;
        let run = ids.get(start..start + count)?;
        if run.iter().any(|&id| id != image_token_id) {
            return None;
        }
        ranges.push((start, count));
        cursor = start + count;
    }
    ids[cursor..]
        .iter()
        .all(|&id| id != image_token_id)
        .then_some(ranges)
}

impl Inkling2ImageProcessor {
    fn expand_prompt(
        prompt: &str,
        image_token: &str,
        grids: &[(usize, usize)],
    ) -> anyhow::Result<String> {
        let placeholder_count = prompt.matches(image_token).count();
        if placeholder_count != grids.len() {
            return Err(InputsProcessorValidationError(format!(
                "The number of `{image_token}` tokens ({placeholder_count}) must match the number of images ({})",
                grids.len()
            ))
            .into());
        }
        let mut result = String::with_capacity(prompt.len());
        let mut splits = prompt.split(image_token);
        result.push_str(splits.next().unwrap_or_default());
        for (&(rows, cols), rest) in grids.iter().zip(splits) {
            result.push_str(&image_token.repeat(rows * cols));
            result.push_str(rest);
        }
        Ok(result)
    }

    fn cached_or_preprocess(
        &self,
        seq: &mut Sequence,
        config: &PreProcessorConfig,
        device: &Device,
    ) -> Result<PreprocessedForSeq> {
        if let (Some(pixel_values), Some(grids)) = (
            &seq.multimodal.cached_pixel_values,
            &seq.multimodal.cached_spatial_shapes,
        ) {
            return Ok(PreprocessedForSeq {
                pixel_values: pixel_values.clone(),
                grids: grids
                    .to_vec2::<u32>()?
                    .into_iter()
                    .map(|grid| (grid[0] as usize, grid[1] as usize))
                    .collect(),
            });
        }
        let preprocessed = self.preprocess(
            seq.take_images()
                .expect("Need to have images by this point."),
            vec![],
            config,
            device,
            (usize::MAX, usize::MAX),
        )?;
        let grids = preprocessed
            .image_sizes_all
            .expect("Inkling2 returns image grids")
            .into_iter()
            .map(|(rows, cols)| (rows as usize, cols as usize))
            .collect::<Vec<_>>();
        seq.multimodal.cached_pixel_values = Some(preprocessed.pixel_values.clone());
        seq.multimodal.cached_spatial_shapes = Some(Tensor::from_vec(
            grids
                .iter()
                .flat_map(|&(rows, cols)| [rows as u32, cols as u32])
                .collect(),
            (grids.len(), 2),
            &Device::Cpu,
        )?);
        Ok(PreprocessedForSeq {
            pixel_values: preprocessed.pixel_values,
            grids,
        })
    }

    fn maybe_expand_prompt(
        &self,
        tokenizer: &Tokenizer,
        seq: &mut Sequence,
        processed: &PreprocessedForSeq,
        paged_attn_metadata: Option<&mut PagedAttentionMeta>,
    ) -> anyhow::Result<()> {
        if seq.multimodal.has_changed_prompt {
            return Ok(());
        }
        let image_token = tokenizer
            .id_to_token(self.image_token_id)
            .ok_or_else(|| anyhow::Error::msg("Inkling2 tokenizer is missing the image token"))?;
        let prompt = Self::expand_prompt(seq.get_initial_prompt(), &image_token, &processed.grids)?;
        seq.set_initial_prompt(prompt.clone());
        let ids = tokenizer
            .encode_fast(prompt, false)
            .map_err(|err| anyhow::anyhow!(err.to_string()))?
            .get_ids()
            .to_vec();
        if seq.mm_features().is_empty() {
            let hashes = seq
                .image_hashes()
                .ok_or_else(|| anyhow::Error::msg("Inkling2 images are missing content hashes"))?
                .to_vec();
            let tokens_per_image = processed
                .grids
                .iter()
                .map(|(rows, cols)| rows * cols)
                .collect::<Vec<_>>();
            let ranges = image_token_ranges(&ids, self.image_token_id, &tokens_per_image)
                .ok_or_else(|| {
                    anyhow::Error::msg("Inkling2 expanded prompt does not match its image grids")
                })?;
            seq.set_mm_features(build_mm_features_from_ranges(
                &ranges,
                &hashes,
                MultimodalKind::Image,
            ));
        }
        seq.set_toks_and_reallocate(ids, paged_attn_metadata);
        seq.multimodal.has_changed_prompt = true;
        Ok(())
    }

    fn select_images(
        processed: &PreprocessedForSeq,
        image_range: Range<usize>,
    ) -> Result<Option<SelectedImages>> {
        let tokens = |grids: &[(usize, usize)]| -> usize {
            grids.iter().map(|(rows, cols)| rows * cols).sum()
        };
        let Some(selected) = processed.grids.get(image_range.clone()) else {
            candle_core::bail!(
                "Inkling2 image range {image_range:?} exceeds {} preprocessed images",
                processed.grids.len()
            );
        };
        if selected.is_empty() {
            return Ok(None);
        }
        let start = tokens(&processed.grids[..image_range.start]);
        Ok(Some((
            processed.pixel_values.narrow(0, start, tokens(selected))?,
            selected.to_vec(),
        )))
    }
}

impl InputsProcessor for Inkling2ImageProcessor {
    fn get_type(&self) -> InputsProcessorType {
        InputsProcessorType::Vision
    }

    fn prepare_for_paged_prompt_planning(
        &self,
        tokenizer: Option<Arc<Tokenizer>>,
        input_seqs: &mut [&mut Sequence],
        device: &Device,
        other_config: Option<Arc<dyn Any>>,
        mut paged_attn_metadata: Option<&mut PagedAttentionMeta>,
    ) -> anyhow::Result<()> {
        let Some(tokenizer) = tokenizer else {
            anyhow::bail!("Inkling2 image processor requires a tokenizer");
        };
        if !input_seqs.iter().any(|seq| seq.has_images()) {
            return Ok(());
        }
        let config = other_config.expect("Need a PreProcessorConfig config.");
        let config: &PreProcessorConfig = config.downcast_ref().expect("Downcast failed.");
        for seq in input_seqs {
            if !seq.has_images() || seq.multimodal.has_changed_prompt {
                continue;
            }
            let processed = self.cached_or_preprocess(seq, config, device)?;
            self.maybe_expand_prompt(
                &tokenizer,
                seq,
                &processed,
                paged_attn_metadata.as_deref_mut(),
            )?;
        }
        Ok(())
    }

    fn process_inputs(
        &self,
        tokenizer: Option<Arc<Tokenizer>>,
        input_seqs: &mut [&mut Sequence],
        is_prompt: bool,
        is_xlora: bool,
        device: &Device,
        no_kv_cache: bool,
        last_n_context_len: Option<(usize, usize)>,
        return_raw_logits: bool,
        sliding_window: Option<usize>,
        other_config: Option<Arc<dyn Any>>,
        mut paged_attn_metadata: Option<PagedAttentionMeta>,
        mapper: Option<&dyn DeviceMapper>,
    ) -> anyhow::Result<InputProcessorOutput> {
        if is_xlora {
            anyhow::bail!("Cannot make inputs for X-LoRA vision model.");
        }
        if no_kv_cache {
            anyhow::bail!("Vision model must have kv cache.");
        }
        let Some(tokenizer) = tokenizer else {
            anyhow::bail!("Inkling2 image processor requires a tokenizer");
        };
        let config = other_config.expect("Need a PreProcessorConfig config.");
        let config: &PreProcessorConfig = config.downcast_ref().expect("Downcast failed.");

        let mut pixel_values_accum = Vec::new();
        let mut grids = Vec::new();
        let mut image_hashes = Vec::new();
        if is_prompt {
            for seq in input_seqs.iter_mut().filter(|seq| seq.has_images()) {
                let processed = self.cached_or_preprocess(seq, config, device)?;
                self.maybe_expand_prompt(
                    &tokenizer,
                    seq,
                    &processed,
                    paged_attn_metadata.as_mut(),
                )?;
                let image_count = processed.grids.len();
                let image_range = if seq.is_chunked_prefill_view() {
                    seq.active_local_multimodal_item_range(MultimodalKind::Image, image_count)
                        .ok_or_else(|| {
                            candle_core::Error::msg(
                                "Inkling2 image chunk is missing its active image range",
                            )
                        })?
                } else {
                    seq.count_prefix_cached_mm_items_by_kind(MultimodalKind::Image)..image_count
                };
                if let Some((pixel_values, selected)) =
                    Self::select_images(&processed, image_range.clone())?
                {
                    pixel_values_accum.push(pixel_values);
                    grids.extend(selected);
                    image_hashes.extend(
                        seq.image_hashes()
                            .and_then(|hashes| hashes.get(image_range))
                            .into_iter()
                            .flatten(),
                    );
                }
            }
        }

        let text_models_inputs_processor::InnerInputProcessorOutput {
            inputs:
                text_models_inputs_processor::InputMetadata {
                    input,
                    positions,
                    context_lens,
                    position_ids,
                    paged_attn_meta,
                    flash_meta,
                },
            seq_indices,
        } = if is_prompt {
            get_prompt_input(
                input_seqs
                    .iter()
                    .map(|seq| seq.get_toks())
                    .collect::<Vec<_>>(),
                input_seqs,
                device,
                last_n_context_len,
                return_raw_logits,
                paged_attn_metadata.as_mut(),
                mapper,
                sliding_window,
            )?
        } else {
            get_completion_input(
                input_seqs
                    .iter()
                    .map(|seq| seq.get_toks())
                    .collect::<Vec<_>>(),
                input_seqs,
                device,
                no_kv_cache,
                last_n_context_len,
                return_raw_logits,
                paged_attn_metadata.as_mut(),
                mapper,
                sliding_window,
            )?
        };

        let pixel_values = if pixel_values_accum.is_empty() {
            None
        } else {
            Some(Tensor::cat(&pixel_values_accum, 0)?)
        };
        Ok(InputProcessorOutput {
            inputs: Box::new(ModelInputs {
                input_ids: input,
                seqlen_offsets: positions,
                context_lens,
                position_ids,
                pixel_values,
                model_specific_args: Box::new(Inkling2SpecificArgs {
                    grids,
                    image_hashes,
                }),
                paged_attn_meta,
                flash_meta,
                recurrent_batch_kind: crate::pipeline::recurrent_batch_kind_for_input(
                    is_prompt,
                    crate::speculative::staging::staged_batch_width(input_seqs).is_some(),
                ),
                adapter_leases: crate::vision_models::adapter_leases(input_seqs, &seq_indices),
            }),
            seq_indices,
        })
    }
}

impl ImagePreProcessor for Inkling2ImageProcessor {
    const DEFAULT_MEAN: [f64; 3] = [0.5, 0.5, 0.5];
    const DEFAULT_STD: [f64; 3] = [0.5, 0.5, 0.5];

    fn preprocess(
        &self,
        images: Vec<DynamicImage>,
        videos: Vec<Vec<DynamicImage>>,
        config: &PreProcessorConfig,
        device: &Device,
        _batch_info: (usize, usize),
    ) -> Result<PreprocessedImages> {
        assert!(videos.is_empty());
        if images.is_empty() {
            candle_core::bail!("Inkling2 preprocessing received no images");
        }
        let Some(side) = self.token_patch_size else {
            candle_core::bail!("This Inkling2 model was loaded without a vision tower");
        };
        let rescale = if config.do_rescale.unwrap_or(true) {
            config.rescale_factor.unwrap_or(1.0 / 255.0) as f32
        } else {
            1.0
        };
        let (mean, std) = if config.do_normalize.unwrap_or(true) {
            (
                config.image_mean.unwrap_or(Self::DEFAULT_MEAN),
                config.image_std.unwrap_or(Self::DEFAULT_STD),
            )
        } else {
            ([0.0; 3], [1.0; 3])
        };
        let normalize = |value: f32, channel: usize| {
            (value * rescale - mean[channel] as f32) / std[channel] as f32
        };
        let padding: [f32; CHANNELS] = std::array::from_fn(|channel| normalize(PAD_VALUE, channel));

        let token_elems = side * side * CHANNELS;
        let mut pixels = Vec::new();
        let mut grids = Vec::with_capacity(images.len());
        for image in &images {
            let rgb = composite_rgb(image);
            let (width, height) = (rgb.width() as usize, rgb.height() as usize);
            let (rows, cols) = (height.div_ceil(side), width.div_ceil(side));
            let raw = rgb.as_raw();
            let base = pixels.len();
            pixels.resize(base + rows * cols * token_elems, 0f32);
            // One [side, side, channels] patch per token, tokens in raster order.
            for (token, patch) in pixels[base..].chunks_exact_mut(token_elems).enumerate() {
                let (top, left) = ((token / cols) * side, (token % cols) * side);
                for (pixel_idx, out) in patch.as_chunks_mut::<CHANNELS>().0.iter_mut().enumerate() {
                    let (y, x) = (top + pixel_idx / side, left + pixel_idx % side);
                    if y < height && x < width {
                        let offset = (y * width + x) * CHANNELS;
                        for channel in 0..CHANNELS {
                            out[channel] = normalize(raw[offset + channel] as f32, channel);
                        }
                    } else {
                        out.copy_from_slice(&padding);
                    }
                }
            }
            grids.push((rows as u32, cols as u32));
        }

        let tokens = pixels.len() / token_elems;
        Ok(PreprocessedImages {
            pixel_values: Tensor::from_vec(pixels, (tokens, side, side, CHANNELS), device)?,
            pixel_attention_mask: None,
            image_sizes: None,
            num_img_tokens: None,
            aspect_ratio_ids: None,
            aspect_ratio_mask: None,
            num_tiles: None,
            image_grid_thw: None,
            video_grid_thw: None,
            rows: None,
            cols: None,
            pixel_values_list: None,
            tgt_sizes: None,
            image_sizes_all: Some(grids),
            num_crops: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const IMAGE_ID: u32 = 7;

    fn processor() -> Inkling2ImageProcessor {
        Inkling2ImageProcessor {
            token_patch_size: Some(4),
            image_token_id: IMAGE_ID,
        }
    }

    #[test]
    fn prompt_expansion_repeats_one_placeholder_per_token() {
        let prompt =
            Inkling2ImageProcessor::expand_prompt("a<i>b<i>c", "<i>", &[(1, 2), (2, 2)]).unwrap();
        assert_eq!(prompt, "a<i><i>b<i><i><i><i>c");
        let error = Inkling2ImageProcessor::expand_prompt("a", "<i>", &[(1, 1)]).unwrap_err();
        assert!(error.is::<InputsProcessorValidationError>());
    }

    #[test]
    fn adjacent_images_keep_separate_token_ranges() {
        let ids = [1, IMAGE_ID, IMAGE_ID, IMAGE_ID, 2];
        assert_eq!(
            image_token_ranges(&ids, IMAGE_ID, &[2, 1]),
            Some(vec![(1, 2), (3, 1)])
        );
        assert_eq!(image_token_ranges(&ids, IMAGE_ID, &[2]), None);
        assert_eq!(image_token_ranges(&ids, IMAGE_ID, &[4]), None);
    }

    #[test]
    fn images_are_padded_to_whole_tokens() {
        let image =
            DynamicImage::ImageRgb8(image::RgbImage::from_pixel(5, 3, image::Rgb([255; 3])));
        let processed = processor()
            .preprocess(
                vec![image],
                vec![],
                &PreProcessorConfig::default(),
                &Device::Cpu,
                (1, 1),
            )
            .unwrap();
        assert_eq!(processed.image_sizes_all, Some(vec![(1, 2)]));
        assert_eq!(processed.pixel_values.dims(), &[2, 4, 4, 3]);
        let values = processed
            .pixel_values
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!((values[0] - 1.0).abs() < 1e-6);
        let padded = (PAD_VALUE / 255.0 - 0.5) / 0.5;
        assert!((values[values.len() - 1] - padded).abs() < 1e-6);
    }

    #[test]
    fn transparent_pixels_show_the_checkerboard() {
        let image =
            DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(16, 8, image::Rgba([0; 4])));
        let rgb = composite_rgb(&image);
        assert_eq!(rgb.get_pixel(0, 0).0, [CHECKER_LIGHT as u8; 3]);
        assert_eq!(rgb.get_pixel(8, 0).0, [CHECKER_DARK as u8; 3]);
    }
}
