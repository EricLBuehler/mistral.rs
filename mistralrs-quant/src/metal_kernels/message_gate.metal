#include <metal_stdlib>
using namespace metal;

// One threadgroup per (down row, token row); sums holds 4 * threads floats.
kernel void message_gate_down_float(
    device const float *hidden [[buffer(0)]],
    device const float *message [[buffer(1)]],
    device const float *weights [[buffer(2)]], device float *low [[buffer(3)]],
    constant uint &width [[buffer(4)]], constant uint &rank [[buffer(5)]],
    constant float &eps [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 group [[threadgroup_position_in_grid]],
    uint3 tg_size3 [[threads_per_threadgroup]],
    threadgroup float *sums [[threadgroup(0)]]) {
  const uint tg_size = tg_size3.x;
  const ulong base = (ulong)group.y * width;
  const ulong down = (ulong)group.x * 2 * width;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint c = tid; c < width; c += tg_size) {
    const float h = hidden[base + c];
    const float m = message[base + c];
    acc[0] += h * h;
    acc[1] += m * m;
    acc[2] += weights[down + c] * h;
    acc[3] += weights[down + width + c] * m;
  }
  for (uint s = 0; s < 4; ++s) {
    sums[s * tg_size + tid] = acc[s];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint span = tg_size / 2; span > 0; span >>= 1) {
    if (tid < span) {
      for (uint s = 0; s < 4; ++s) {
        sums[s * tg_size + tid] += sums[s * tg_size + tid + span];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) {
    const float hidden_scale = rsqrt(sums[0] / float(width) + eps);
    const float message_scale = rsqrt(sums[tg_size] / float(width) + eps);
    low[(ulong)group.y * rank + group.x] =
        sums[2 * tg_size] * hidden_scale + sums[3 * tg_size] * message_scale;
  }
}

// Rows of weights[1] hold width forget columns followed by width gain columns.
kernel void message_gate_expand_float(
    device const float *hidden [[buffer(0)]],
    device const float *message [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    device const float *low [[buffer(3)]], device float *out [[buffer(4)]],
    constant uint &n [[buffer(5)]], constant uint &width [[buffer(6)]],
    constant uint &rank [[buffer(7)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid >= n) {
    return;
  }
  const uint c = tid % width;
  const ulong row_low = (ulong)(tid / width) * rank;
  const ulong expand = (ulong)rank * 2 * width;
  float forget = 0.0f;
  float gain = 0.0f;
  for (uint r = 0; r < rank; ++r) {
    const float value = low[row_low + r];
    forget += value * weights[expand + (ulong)r * 2 * width + c];
    gain += value * weights[expand + (ulong)r * 2 * width + width + c];
  }
  const float h = hidden[tid];
  out[tid] = h - precise::tanh(forget) * h + precise::tanh(gain) * message[tid];
}
