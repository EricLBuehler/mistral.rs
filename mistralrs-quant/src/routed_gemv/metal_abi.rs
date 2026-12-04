//! Host view of `metal_kernels/routed_qmv.metal`: launch geometry, parameter block and kernel names.

use candle_core::DType;

use super::RoutedCodec;

pub(crate) const METAL_ROUTED_THREADS: usize = 64;
pub(crate) const METAL_ROUTED_GROUP_OUTPUTS: usize = 8;
pub(crate) const METAL_SIMD_WIDTH: usize = 32;
// Each lane votes for two routes, so a simdgroup tracks the sharers of at most this many.
pub(crate) const METAL_SHARED_MAX_ROUTES: usize = 64;
// A single token never routes one expert twice, so it keeps the per-route kernel and its dispatch.
pub(crate) const METAL_SHARED_MIN_TOKENS: usize = 2;
/// Kernel argument order: parameter block, packed weights, scales, affine offsets, bias, input, ids, output.
pub(crate) const METAL_ROUTED_BUFFERS: [&str; 8] =
    ["p", "w", "scales", "aux", "bias", "x", "ids", "y"];
const LANE_VALUES: usize = 8;
const AFQ_BITS: [usize; 5] = [2, 3, 4, 6, 8];
const AFQ_GROUPS: [usize; 3] = [32, 64, 128];
const MXFP4_GROUP: usize = 32;

/// `RoutedQmvParams` of routed_qmv.metal.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MetalRoutedParams {
    pub in_vec_size: u32,
    pub out_vec_size: u32,
    pub routes: u32,
    pub topk: u32,
    pub input_routes: u32,
    pub has_bias: u32,
    pub bias_expert: u32,
}

const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(size_of::<MetalRoutedParams>() == 28);
    assert!(offset_of!(MetalRoutedParams, in_vec_size) == 0);
    assert!(offset_of!(MetalRoutedParams, out_vec_size) == 4);
    assert!(offset_of!(MetalRoutedParams, routes) == 8);
    assert!(offset_of!(MetalRoutedParams, topk) == 12);
    assert!(offset_of!(MetalRoutedParams, input_routes) == 16);
    assert!(offset_of!(MetalRoutedParams, has_bias) == 20);
    assert!(offset_of!(MetalRoutedParams, bias_expert) == 24);
    assert!(METAL_ROUTED_THREADS.is_multiple_of(METAL_SIMD_WIDTH));
    assert!(METAL_SHARED_MAX_ROUTES == 2 * METAL_SIMD_WIDTH);
    assert!(MXFP4_GROUP.is_multiple_of(LANE_VALUES) && AFQ_GROUPS[0].is_multiple_of(LANE_VALUES));
};

/// Routes `[tokens, topk]` over `[_, n, k]` experts, with one input row per token or per route.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MetalRoutedShape {
    pub tokens: usize,
    pub topk: usize,
    pub input_routes: usize,
    pub n: usize,
    pub k: usize,
}

impl MetalRoutedShape {
    /// Whether the batch runs the shared-route kernel instead of each format's per-route gather.
    pub(crate) fn shares_routes(&self) -> bool {
        self.tokens >= METAL_SHARED_MIN_TOKENS
            && self.topk > 0
            && self.tokens * self.topk <= METAL_SHARED_MAX_ROUTES
    }

    /// `bias_rank` is 2 for a per-expert `[E, N]` bias and 1 for a shared `[N]` one.
    pub(crate) fn params(&self, bias_rank: Option<usize>) -> Option<MetalRoutedParams> {
        let field = |value: usize| u32::try_from(value).ok();
        Some(MetalRoutedParams {
            in_vec_size: field(self.k)?,
            out_vec_size: field(self.n)?,
            routes: field(self.tokens * self.topk)?,
            topk: field(self.topk)?,
            input_routes: field(self.input_routes)?,
            has_bias: u32::from(bias_rank.is_some()),
            bias_expert: if bias_rank == Some(2) {
                field(self.n)?
            } else {
                0
            },
        })
    }

    /// Threadgroups along x; y is one per route.
    pub(crate) fn tiles(&self) -> usize {
        self.n.div_ceil(METAL_ROUTED_GROUP_OUTPUTS)
    }
}

fn type_name(dtype: DType) -> Option<&'static str> {
    match dtype {
        DType::F32 => Some("float"),
        DType::F16 => Some("float16_t"),
        DType::BF16 => Some("bfloat16_t"),
        _ => None,
    }
}

/// The routed_qmv.metal instantiation for `codec`, `None` for codecs and shapes it does not cover.
pub(crate) fn kernel_name(codec: RoutedCodec, dtype: DType, k: usize) -> Option<String> {
    let ty = type_name(dtype)?;
    match codec {
        RoutedCodec::Afq { bits, group }
            if AFQ_BITS.contains(&bits)
                && AFQ_GROUPS.contains(&group)
                && k.is_multiple_of(group) =>
        {
            Some(format!("routed_qmv_afq_{ty}_gs_{group}_b_{bits}"))
        }
        RoutedCodec::Mxfp4 if k.is_multiple_of(MXFP4_GROUP) => {
            Some(format!("routed_qmv_mxfp4_{ty}"))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHADER: &str = include_str!("../metal_kernels/routed_qmv.metal");
    const DTYPES: [DType; 3] = [DType::F32, DType::F16, DType::BF16];
    const KERNELS: [&str; 2] = ["routed_qmv_afq(", "routed_qmv_mxfp4("];

    fn shader_define(name: &str) -> usize {
        SHADER
            .lines()
            .find_map(|line| {
                let value = line.strip_prefix("#define ")?.strip_prefix(name)?;
                value.trim().parse().ok()
            })
            .unwrap()
    }

    fn shader_constant(name: &str) -> usize {
        let (_, value) = SHADER
            .split_once(&format!("constexpr constant uint {name} = "))
            .unwrap();
        value.split_once(';').unwrap().0.trim().parse().unwrap()
    }

    // Argument names of a kernel in `[[buffer(i)]]` order.
    fn kernel_buffers(kernel: &str) -> Vec<String> {
        let (_, signature) = SHADER.split_once(kernel).unwrap();
        let (signature, _) = signature.split_once("uint3 group").unwrap();
        signature
            .split(',')
            .filter_map(|argument| argument.split_once("[[buffer("))
            .enumerate()
            .map(|(index, (declaration, attribute))| {
                assert_eq!(attribute.split_once(')').unwrap().0, index.to_string());
                let name = declaration.trim().rsplit([' ', '*', '&']).next().unwrap();
                name.to_string()
            })
            .collect()
    }

    #[test]
    fn metal_routed_shader_matches_host() {
        assert_eq!(shader_define("ROUTED_QMV_THREADS"), METAL_ROUTED_THREADS);
        assert_eq!(
            shader_define("ROUTED_QMV_GROUP_OUTPUTS"),
            METAL_ROUTED_GROUP_OUTPUTS
        );
        assert_eq!(
            shader_define("ROUTED_QMV_MAX_ROUTES"),
            METAL_SHARED_MAX_ROUTES
        );
        assert_eq!(shader_constant("kRoutedQmvWidth"), METAL_SIMD_WIDTH);
        assert_eq!(shader_constant("kRoutedQmvLane"), LANE_VALUES);
        assert_eq!(shader_constant("kRoutedQmvMxGroup"), MXFP4_GROUP);
        let (_, body) = SHADER.split_once("struct RoutedQmvParams {").unwrap();
        let fields: Vec<&str> = body
            .split_once('}')
            .unwrap()
            .0
            .split(';')
            .map(str::trim)
            .filter(|field| !field.is_empty())
            .collect();
        assert_eq!(
            fields,
            [
                "uint in_vec_size",
                "uint out_vec_size",
                "uint routes",
                "uint topk",
                "uint input_routes",
                "uint has_bias",
                "uint bias_expert",
            ]
        );
        for kernel in KERNELS {
            assert_eq!(kernel_buffers(kernel), METAL_ROUTED_BUFFERS, "{kernel}");
        }
    }

    #[test]
    fn metal_routed_kernel_names_are_instantiated() {
        for ty in DTYPES.map(|dtype| type_name(dtype).unwrap()) {
            assert!(SHADER.contains(&format!("instantiate_routed_qmv({ty})")));
        }
        assert!(SHADER.contains(r##""routed_qmv_afq_" #type "_gs_" #group_size "_b_" #bits"##));
        assert!(SHADER.contains(r##""routed_qmv_mxfp4_" #type"##));
        for bits in AFQ_BITS {
            assert!(SHADER.contains(&format!("instantiate_routed_qmv_afq_groups(type, {bits})")));
            for group in AFQ_GROUPS {
                assert!(
                    SHADER.contains(&format!("instantiate_routed_qmv_afq(type, {group}, bits)"))
                );
                let codec = RoutedCodec::Afq { bits, group };
                assert_eq!(
                    kernel_name(codec, DType::BF16, 2 * group).unwrap(),
                    format!("routed_qmv_afq_bfloat16_t_gs_{group}_b_{bits}")
                );
                assert!(kernel_name(codec, DType::BF16, group / 2).is_none());
            }
        }
        assert_eq!(
            kernel_name(RoutedCodec::Mxfp4, DType::F16, 64).unwrap(),
            "routed_qmv_mxfp4_float16_t"
        );
        assert!(kernel_name(RoutedCodec::Mxfp8, DType::F16, 64).is_none());
        assert!(kernel_name(RoutedCodec::Afq { bits: 5, group: 64 }, DType::F32, 64).is_none());
        assert!(kernel_name(RoutedCodec::Mxfp4, DType::U8, 64).is_none());
    }

    #[test]
    fn metal_routed_sharing_thresholds() {
        let shape = |tokens, topk| MetalRoutedShape {
            tokens,
            topk,
            input_routes: 1,
            n: 17,
            k: 64,
        };
        assert!(!shape(1, 8).shares_routes());
        assert!(!shape(1, 64).shares_routes());
        for (tokens, topk) in [(2, 1), (2, 8), (3, 5), (7, 8), (8, 8), (4, 16), (64, 1)] {
            assert!(shape(tokens, topk).shares_routes(), "{tokens}x{topk}");
        }
        for (tokens, topk) in [(5, 16), (8, 16), (9, 8), (16, 8), (65, 1)] {
            assert!(!shape(tokens, topk).shares_routes(), "{tokens}x{topk}");
        }
        assert_eq!(shape(3, 5).tiles(), 3);
        assert_eq!(
            shape(3, 5).params(Some(2)).unwrap(),
            MetalRoutedParams {
                in_vec_size: 64,
                out_vec_size: 17,
                routes: 15,
                topk: 5,
                input_routes: 1,
                has_bias: 1,
                bias_expert: 17,
            }
        );
        let shared = shape(3, 5).params(Some(1)).unwrap();
        assert_eq!((shared.has_bias, shared.bias_expert), (1, 0));
        assert_eq!(shape(3, 5).params(None).unwrap().has_bias, 0);
    }
}
