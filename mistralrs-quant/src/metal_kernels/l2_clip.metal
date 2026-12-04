#include <metal_stdlib>
using namespace metal;

// One threadgroup per row: scales the row so its L2 norm is at most threshold.
kernel void l2_clip_float(device const float *xs [[buffer(0)]],
                          device float *out [[buffer(1)]],
                          constant uint &cols [[buffer(2)]],
                          constant float &threshold [[buffer(3)]],
                          constant float &eps [[buffer(4)]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint row [[threadgroup_position_in_grid]],
                          uint tg_size [[threads_per_threadgroup]],
                          threadgroup float *sums [[threadgroup(0)]]) {
  const ulong base = (ulong)row * cols;
  float acc = 0.0f;
  for (uint c = tid; c < cols; c += tg_size) {
    const float value = xs[base + c];
    acc += value * value;
  }
  sums[tid] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint width = tg_size / 2; width > 0; width >>= 1) {
    if (tid < width) {
      sums[tid] += sums[tid + width];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float factor = min(threshold / (precise::sqrt(sums[0]) + eps), 1.0f);
  for (uint c = tid; c < cols; c += tg_size) {
    out[base + c] = xs[base + c] * factor;
  }
}
