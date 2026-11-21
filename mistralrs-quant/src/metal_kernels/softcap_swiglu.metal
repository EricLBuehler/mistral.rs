#include <metal_stdlib>
using namespace metal;

// width 0 reads interleaved gate/up pairs; otherwise each row holds `width` gates then `width` ups.
template <typename T>
[[kernel]] void softcap_swiglu(const device T *gate_up [[buffer(0)]],
                               device T *out [[buffer(1)]],
                               constant uint &n [[buffer(2)]],
                               constant uint &width [[buffer(3)]],
                               constant float &gate_cap [[buffer(4)]],
                               constant float &up_cap [[buffer(5)]],
                               uint tid [[thread_position_in_grid]]) {
  if (tid >= n) {
    return;
  }
  ulong gate_idx = 2 * (ulong)tid;
  ulong up_idx = gate_idx + 1;
  if (width > 0) {
    gate_idx = (ulong)(tid / width) * 2 * width + tid % width;
    up_idx = gate_idx + width;
  }
  const float gate = float(gate_up[gate_idx]);
  const float up = float(gate_up[up_idx]);
  const float silu =
      precise::tanh(gate / gate_cap) * gate_cap / (1.0f + precise::exp(-gate));
  out[tid] = T(silu * precise::tanh(up / up_cap) * up_cap);
}

#define instantiate_softcap_swiglu(type)                                       \
  template [[host_name("softcap_swiglu_" #type)]] [[kernel]] void              \
  softcap_swiglu<type>(const device type *gate_up [[buffer(0)]],               \
                       device type *out [[buffer(1)]],                         \
                       constant uint &n [[buffer(2)]],                         \
                       constant uint &width [[buffer(3)]],                     \
                       constant float &gate_cap [[buffer(4)]],                 \
                       constant float &up_cap [[buffer(5)]],                   \
                       uint tid [[thread_position_in_grid]]);

instantiate_softcap_swiglu(float);
instantiate_softcap_swiglu(half);
#if __METAL_VERSION__ >= 310
instantiate_softcap_swiglu(bfloat);
#endif
