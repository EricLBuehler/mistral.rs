#include <metal_stdlib>
using namespace metal;

#define QUERY_MIX_MAX_SOURCES 16

// One threadgroup per (row, query); dots holds (n_sources + 2) * threads partial sums.
kernel void query_mix_float(device const float *sources [[buffer(0)]],
                            device const float *partial [[buffer(1)]],
                            device const float *queries [[buffer(2)]],
                            device float *out [[buffer(3)]],
                            constant uint &n_sources [[buffer(4)]],
                            constant uint &n_queries [[buffer(5)]],
                            constant uint &hidden [[buffer(6)]],
                            constant float &scale [[buffer(7)]],
                            constant float &eps [[buffer(8)]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint group [[threadgroup_position_in_grid]],
                            uint tg_size [[threads_per_threadgroup]],
                            threadgroup float *dots [[threadgroup(0)]]) {
  const ulong row = group / n_queries;
  const ulong src = row * n_sources * hidden;
  const ulong part = row * hidden;
  const ulong query = (ulong)(group % n_queries) * hidden;

  float acc[QUERY_MIX_MAX_SOURCES + 1];
  for (uint s = 0; s < n_sources + 2; ++s) {
    acc[s] = 0.0f;
  }
  for (uint c = tid; c < hidden; c += tg_size) {
    const float q = queries[query + c];
    const float p = partial[part + c];
    for (uint s = 0; s < n_sources; ++s) {
      acc[s] += sources[src + (ulong)s * hidden + c] * q;
    }
    acc[n_sources] += p * q;
    acc[n_sources + 1] += p * p;
  }
  for (uint s = 0; s < n_sources + 2; ++s) {
    dots[s * tg_size + tid] = acc[s];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint width = tg_size / 2; width > 0; width >>= 1) {
    if (tid < width) {
      for (uint s = 0; s < n_sources + 2; ++s) {
        dots[s * tg_size + tid] += dots[s * tg_size + tid + width];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float partial_scale =
      rsqrt(dots[(n_sources + 1) * tg_size] / float(hidden) + eps);
  float peak = -INFINITY;
  for (uint s = 0; s <= n_sources; ++s) {
    acc[s] = dots[s * tg_size] * scale;
    if (s == n_sources) {
      acc[s] *= partial_scale;
    }
    peak = max(peak, acc[s]);
  }
  float total = 0.0f;
  for (uint s = 0; s <= n_sources; ++s) {
    acc[s] = precise::exp(acc[s] - peak);
    total += acc[s];
  }
  for (uint s = 0; s <= n_sources; ++s) {
    acc[s] /= total;
  }
  const float partial_weight = acc[n_sources] * partial_scale;
  const ulong dst = (ulong)group * hidden;
  for (uint c = tid; c < hidden; c += tg_size) {
    float mixed = partial_weight * partial[part + c];
    for (uint s = 0; s < n_sources; ++s) {
      mixed += acc[s] * sources[src + (ulong)s * hidden + c];
    }
    out[dst + c] = mixed;
  }
}
