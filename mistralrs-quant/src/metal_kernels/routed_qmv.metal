#include "utils.metal"
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;

typedef half float16_t;

#define ROUTED_QMV_THREADS 64
#define ROUTED_QMV_GROUP_OUTPUTS 8
#define ROUTED_QMV_MAX_ROUTES 64
#define ROUTED_QMV_ROWS 4

constexpr constant uint kRoutedQmvWidth = 32;
constexpr constant uint kRoutedQmvLane = 8;
constexpr constant uint kRoutedQmvOutputs =
    ROUTED_QMV_GROUP_OUTPUTS / (ROUTED_QMV_THREADS / kRoutedQmvWidth);
constexpr constant uint kRoutedQmvMxGroup = 32;

constant float kRoutedQmvFp4[8] = {0.0f, 0.5f, 1.0f, 1.5f,
                                   2.0f, 3.0f, 4.0f, 6.0f};

struct RoutedQmvParams {
  uint in_vec_size;
  uint out_vec_size;
  uint routes;
  uint topk;
  uint input_routes;
  uint has_bias;
  uint bias_expert;
};

// Affine codes are one LSB-first bitstream per row, so a lane's 8 values start on a byte boundary.
template <typename T, int group_size, int bits> struct RoutedAfqCodec {
  static inline __attribute__((always_inline)) void
  load(const device uchar *w, const device T *scales, const device T *aux,
       ulong row, uint k, uint K, thread float *wf) {
    constexpr uint mask = (1u << bits) - 1u;
    const ulong group = row * (K / group_size) + k / group_size;
    const float scale = float(scales[group]);
    const float offset = float(aux[group]);
    const device uchar *src = w + (row * K + k) * bits / 8;
    uint raw[bits + 1];
#pragma clang loop unroll(full)
    for (uint j = 0; j < bits; ++j) {
      raw[j] = src[j];
    }
    raw[bits] = 0;
#pragma clang loop unroll(full)
    for (uint i = 0; i < kRoutedQmvLane; ++i) {
      const uint at = i * bits;
      const uint code =
          ((raw[at / 8] | (raw[at / 8 + 1] << 8)) >> (at % 8)) & mask;
      wf[i] = fma(scale, float(code), offset);
    }
  }
};

template <typename T> struct RoutedMxfp4Codec {
  static inline __attribute__((always_inline)) float value(uint nibble,
                                                           float scale) {
    const float magnitude = kRoutedQmvFp4[nibble & 7u] * scale;
    return (nibble & 8u) != 0 ? -magnitude : magnitude;
  }

  static inline __attribute__((always_inline)) void
  load(const device uchar *w, const device uchar *scales, const device T *aux,
       ulong row, uint k, uint K, thread float *wf) {
    const ulong group = row * (K / kRoutedQmvMxGroup) + k / kRoutedQmvMxGroup;
    const float scale = as_type<float>(uint(scales[group]) << 23);
    const device uchar *src = w + (row * K + k) / 2;
#pragma clang loop unroll(full)
    for (uint j = 0; j < kRoutedQmvLane / 2; ++j) {
      const uint packed = src[j];
      wf[2 * j] = value(packed & 15u, scale);
      wf[2 * j + 1] = value(packed >> 4, scale);
    }
  }
};

// One pass over 4 output rows of `expert` for up to R routes on it; batch entries past `count` repeat the last.
template <typename T, typename S, typename C, int R>
inline __attribute__((always_inline)) void
routed_qmv_rows(constant RoutedQmvParams &p, const device uchar *w,
                const device S *scales, const device T *aux,
                const device T *bias, const device T *x, device T *y,
                uint expert, const thread uint *batch, uint count,
                uint out_row, uint lane) {
  const uint K = p.in_vec_size;
  const uint N = p.out_vec_size;
  float xs[R][kRoutedQmvLane];
  float result[R][kRoutedQmvOutputs];
  ulong x_row[R];
#pragma clang loop unroll(full)
  for (uint r = 0; r < R; ++r) {
    const uint route = batch[r];
    x_row[r] = ulong(p.input_routes == 1 ? route / p.topk : route) * K;
#pragma clang loop unroll(full)
    for (uint o = 0; o < kRoutedQmvOutputs; ++o) {
      result[r][o] = 0.0f;
    }
  }
  for (uint base = 0; base < K; base += kRoutedQmvWidth * kRoutedQmvLane) {
    const uint k = base + lane * kRoutedQmvLane;
    if (k < K) {
#pragma clang loop unroll(full)
      for (uint r = 0; r < R; ++r) {
        const device T *src = x + x_row[r] + k;
#pragma clang loop unroll(full)
        for (uint i = 0; i < kRoutedQmvLane; ++i) {
          xs[r][i] = float(src[i]);
        }
      }
#pragma clang loop unroll(full)
      for (uint o = 0; o < kRoutedQmvOutputs; ++o) {
        if (out_row + o < N) {
          float wf[kRoutedQmvLane];
          C::load(w, scales, aux, ulong(expert) * N + out_row + o, k, K, wf);
#pragma clang loop unroll(full)
          for (uint r = 0; r < R; ++r) {
            float acc = 0.0f;
#pragma clang loop unroll(full)
            for (uint i = 0; i < kRoutedQmvLane; ++i) {
              acc = fma(wf[i], xs[r][i], acc);
            }
            result[r][o] += acc;
          }
        }
      }
    }
  }
  for (uint r = 0; r < count; ++r) {
    for (uint o = 0; o < kRoutedQmvOutputs; ++o) {
      float total = simd_sum(result[r][o]);
      const uint row = out_row + o;
      if (lane == 0 && row < N) {
        if (p.has_bias != 0) {
          total += float(bias[ulong(expert) * p.bias_expert + row]);
        }
        y[ulong(batch[r]) * N + row] = static_cast<T>(total);
      }
    }
  }
}

// Grid (rows / 8, routes): lane l votes on routes l and l + 32; an expert's first route serves the rest.
template <typename T, typename S, typename C>
inline __attribute__((always_inline)) void
routed_qmv_shared(constant RoutedQmvParams &p, const device uchar *w,
                  const device S *scales, const device T *aux,
                  const device T *bias, const device T *x,
                  const device uint *ids, device T *y, uint3 group, uint sg,
                  uint lane) {
  const uint own = group.y;
  const uint expert = ids[own];
  const uint high = lane + kRoutedQmvWidth;
  const uint bit = 1u << lane;
  uint votes[2];
  votes[0] = simd_or((lane < p.routes && ids[lane] == expert) ? bit : 0u);
  votes[1] = simd_or((high < p.routes && ids[high] == expert) ? bit : 0u);
  const uint below = (1u << (own % kRoutedQmvWidth)) - 1u;
  const bool follower = own < kRoutedQmvWidth
                            ? (votes[0] & below) != 0
                            : (votes[0] != 0 || (votes[1] & below) != 0);
  const uint out_row =
      group.x * ROUTED_QMV_GROUP_OUTPUTS + sg * kRoutedQmvOutputs;
  if (follower || out_row >= p.out_vec_size) {
    return;
  }
  uint route = own;
  while (route < p.routes) {
    uint batch[ROUTED_QMV_ROWS];
    uint count = 0;
    for (; route < p.routes && count < ROUTED_QMV_ROWS; ++route) {
      if (((votes[route / kRoutedQmvWidth] >> (route % kRoutedQmvWidth)) &
           1u) != 0) {
        batch[count] = route;
        count += 1;
      }
    }
    if (count == 1) {
      routed_qmv_rows<T, S, C, 1>(p, w, scales, aux, bias, x, y, expert, batch,
                                  count, out_row, lane);
    } else if (count > 1) {
      for (uint r = count; r < ROUTED_QMV_ROWS; ++r) {
        batch[r] = batch[count - 1];
      }
      routed_qmv_rows<T, S, C, ROUTED_QMV_ROWS>(p, w, scales, aux, bias, x, y,
                                                expert, batch, count, out_row,
                                                lane);
    }
  }
}

template <typename T, int group_size, int bits>
[[kernel]] void
routed_qmv_afq(constant RoutedQmvParams &p [[buffer(0)]],
               const device uchar *w [[buffer(1)]],
               const device T *scales [[buffer(2)]],
               const device T *aux [[buffer(3)]],
               const device T *bias [[buffer(4)]],
               const device T *x [[buffer(5)]],
               const device uint *ids [[buffer(6)]], device T *y [[buffer(7)]],
               uint3 group [[threadgroup_position_in_grid]],
               uint sg [[simdgroup_index_in_threadgroup]],
               uint lane [[thread_index_in_simdgroup]]) {
  routed_qmv_shared<T, T, RoutedAfqCodec<T, group_size, bits>>(
      p, w, scales, aux, bias, x, ids, y, group, sg, lane);
}

template <typename T>
[[kernel]] void
routed_qmv_mxfp4(constant RoutedQmvParams &p [[buffer(0)]],
                 const device uchar *w [[buffer(1)]],
                 const device uchar *scales [[buffer(2)]],
                 const device T *aux [[buffer(3)]],
                 const device T *bias [[buffer(4)]],
                 const device T *x [[buffer(5)]],
                 const device uint *ids [[buffer(6)]],
                 device T *y [[buffer(7)]],
                 uint3 group [[threadgroup_position_in_grid]],
                 uint sg [[simdgroup_index_in_threadgroup]],
                 uint lane [[thread_index_in_simdgroup]]) {
  routed_qmv_shared<T, uchar, RoutedMxfp4Codec<T>>(p, w, scales, aux, bias, x,
                                                   ids, y, group, sg, lane);
}

#define instantiate_routed_qmv_afq(type, group_size, bits)                     \
  instantiate_kernel("routed_qmv_afq_" #type "_gs_" #group_size "_b_" #bits,   \
                     routed_qmv_afq, type, group_size, bits)

#define instantiate_routed_qmv_afq_groups(type, bits)                          \
  instantiate_routed_qmv_afq(type, 32, bits)                                   \
  instantiate_routed_qmv_afq(type, 64, bits)                                   \
  instantiate_routed_qmv_afq(type, 128, bits)

#define instantiate_routed_qmv(type)                                           \
  instantiate_routed_qmv_afq_groups(type, 2)                                   \
  instantiate_routed_qmv_afq_groups(type, 3)                                   \
  instantiate_routed_qmv_afq_groups(type, 4)                                   \
  instantiate_routed_qmv_afq_groups(type, 6)                                   \
  instantiate_routed_qmv_afq_groups(type, 8)                                   \
  instantiate_kernel("routed_qmv_mxfp4_" #type, routed_qmv_mxfp4, type)

// clang-format off
instantiate_routed_qmv(float)
instantiate_routed_qmv(float16_t)
instantiate_routed_qmv(bfloat16_t) // clang-format on
