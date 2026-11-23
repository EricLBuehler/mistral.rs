use candle_core::{backend::BackendStorage, DType, MetalStorage, Result, Storage, Tensor};

use super::{
    metal_abi::{kernel_name, MetalRoutedShape},
    RoutedCodec, RoutedWeights,
};
use crate::metal_kernels::routed_qmv::{call_routed_qmv, RoutedQmvCall, INPUT_BUFFERS};

const LABEL: &str = "routed-qmv";

/// Plain routed gather where the first route on an expert serves every other route on it.
pub(super) fn gather(x: &Tensor, indices: &Tensor, w: &RoutedWeights) -> Result<Option<Tensor>> {
    let (Ok((tokens, topk)), Ok((x_tokens, input_routes, k))) = (indices.dims2(), x.dims3()) else {
        return Ok(None);
    };
    let shape = MetalRoutedShape {
        tokens,
        topk,
        input_routes,
        n: w.n,
        k,
    };
    let dtype = x.dtype();
    if indices.dtype() != DType::U32
        || x_tokens != tokens
        || k != w.k
        || (input_routes != 1 && input_routes != topk)
        || !shape.shares_routes()
    {
        return Ok(None);
    }
    let Some(name) = kernel_name(w.codec, dtype, k) else {
        return Ok(None);
    };
    let (aux, typed) = match w.codec {
        RoutedCodec::Afq { .. } => (
            w.extra.as_ref(),
            w.scales.dtype() == dtype && w.extra.as_ref().is_some_and(|aux| aux.dtype() == dtype),
        ),
        _ => (
            None,
            w.scales.dtype() == DType::U8 && w.data.dtype() == DType::U8,
        ),
    };
    let bias = w.bias.as_ref();
    if !typed || bias.is_some_and(|bias| bias.dtype() != dtype || !(1..=2).contains(&bias.rank())) {
        return Ok(None);
    }
    let Some(params) = shape.params(bias.map(Tensor::rank)) else {
        return Ok(None);
    };
    let x = x.contiguous()?;
    let indices = indices.contiguous()?;
    let x_guard = x.storage_and_layout().0;
    let Storage::Metal(input) = &*x_guard else {
        return Ok(None);
    };
    let input = (input, x.layout().start_offset() * dtype.size_in_bytes());
    // The input slot, and operands a codec lacks (which the kernel never reads), bind the input buffer.
    let operands = [
        Some(&w.data),
        Some(&w.scales),
        aux,
        bias,
        None,
        Some(&indices),
    ];
    if operands.iter().flatten().any(|t| !t.is_contiguous()) {
        return Ok(None);
    }
    let guards = operands.map(|tensor| tensor.map(|tensor| tensor.storage_and_layout().0));
    let mut bound = [input; INPUT_BUFFERS];
    for ((slot, tensor), guard) in bound.iter_mut().zip(operands).zip(&guards) {
        let (Some(tensor), Some(guard)) = (tensor, guard) else {
            continue;
        };
        let Storage::Metal(storage) = &**guard else {
            return Ok(None);
        };
        *slot = (
            storage,
            tensor.layout().start_offset() * tensor.dtype().size_in_bytes(),
        );
    }
    let inputs = bound.map(|(storage, offset)| (storage.buffer(), offset));
    let device = input.0.device();
    let elements = tokens * topk * w.n;
    let output = device.new_buffer(elements, dtype, LABEL)?;
    let encoder = device.command_encoder()?;
    encoder.set_label(LABEL);
    call_routed_qmv(
        device.device(),
        &encoder,
        crate::metal_kernels::Kernels::global(),
        RoutedQmvCall {
            name: &name,
            params,
            inputs,
            output: &output,
            tiles: shape.tiles(),
        },
    )
    .map_err(candle_core::Error::wrap)?;
    drop(encoder);
    Ok(Some(Tensor::from((
        Storage::Metal(MetalStorage::new(output, device.clone(), elements, dtype)),
        (tokens, topk, w.n),
    ))))
}
