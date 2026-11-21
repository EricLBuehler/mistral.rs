#include <metal_stdlib>
using namespace metal;

#define RELATIVE_ATTENTION_THREADS 256

static inline float relative_attention_reduce_max(threadgroup float *shared,
                                                  uint tid, float value) {
  shared[tid] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = RELATIVE_ATTENTION_THREADS / 2; stride > 0;
       stride >>= 1) {
    if (tid < stride) {
      shared[tid] = max(shared[tid], shared[tid + stride]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float out = shared[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return out;
}

static inline float relative_attention_reduce_sum(threadgroup float *shared,
                                                  uint tid, float value) {
  shared[tid] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = RELATIVE_ATTENTION_THREADS / 2; stride > 0;
       stride >>= 1) {
    if (tid < stride) {
      shared[tid] = shared[tid] + shared[tid + stride];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float out = shared[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return out;
}

// One threadgroup per query row: softmax over its causal window with a distance bias and a sink logit.
template <typename T>
[[kernel]] void relative_sink_softmax(
    const device T *logits [[buffer(0)]], const device float *rel [[buffer(1)]],
    const device float *sinks [[buffer(2)]], device T *out [[buffer(3)]],
    constant uint &queries [[buffer(4)]], constant uint &keys [[buffer(5)]],
    constant uint &extent [[buffer(6)]], constant uint &window [[buffer(7)]],
    constant uint &first_distance [[buffer(8)]],
    constant float &scale [[buffer(9)]],
    threadgroup float *shared [[threadgroup(0)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  const uint own = first_distance + row % queries;
  const device T *src = logits + (ulong)row * keys;
  const device float *bias = rel + (ulong)row * extent;
  device T *dst = out + (ulong)row * keys;
  const uint hi = min(keys - 1, own);
  const uint lo = (window > 0 && own + 1 > window) ? own + 1 - window : 0;

  float local_max = -FLT_MAX;
  for (uint key = lo + tid; key <= hi; key += RELATIVE_ATTENTION_THREADS) {
    const uint distance = own - key;
    float value = float(src[key]) * scale;
    if (distance < extent) {
      value += bias[distance];
    }
    local_max = max(local_max, value);
  }
  const float sink = sinks[row];
  const float maximum =
      max(sink, relative_attention_reduce_max(shared, tid, local_max));

  float local_sum = 0.0f;
  for (uint key = lo + tid; key <= hi; key += RELATIVE_ATTENTION_THREADS) {
    const uint distance = own - key;
    float value = float(src[key]) * scale;
    if (distance < extent) {
      value += bias[distance];
    }
    local_sum += exp(value - maximum);
  }
  const float total = exp(sink - maximum) +
                      relative_attention_reduce_sum(shared, tid, local_sum);
  const float inv_total = 1.0f / total;

  for (uint key = tid; key < keys; key += RELATIVE_ATTENTION_THREADS) {
    float prob = 0.0f;
    if (key >= lo && key <= hi) {
      const uint distance = own - key;
      float value = float(src[key]) * scale;
      if (distance < extent) {
        value += bias[distance];
      }
      prob = exp(value - maximum) * inv_total;
    }
    dst[key] = T(prob);
  }
}

// One threadgroup per (sequence, head, key tile): unnormalized partial attention for a single query at
// the end of its paged context. Writes [max logit, weight sum, weighted values] per tile.
template <typename T>
[[kernel]] void paged_relative_sink_tile(
    const device T *query [[buffer(0)]],
    const device T *key_cache [[buffer(1)]],
    const device T *value_cache [[buffer(2)]],
    const device uint *block_tables [[buffer(3)]],
    const device uint *context_lens [[buffer(4)]],
    const device float *rel [[buffer(5)]],
    device float *partials [[buffer(6)]], constant uint &heads [[buffer(7)]],
    constant uint &kv_heads [[buffer(8)]],
    constant uint &head_dim [[buffer(9)]],
    constant uint &block_size [[buffer(10)]],
    constant uint &max_blocks [[buffer(11)]],
    constant uint &extent [[buffer(12)]], constant uint &window [[buffer(13)]],
    constant uint &tiles [[buffer(14)]], constant float &scale [[buffer(15)]],
    threadgroup float *shared [[threadgroup(0)]],
    threadgroup float *weights [[threadgroup(1)]],
    threadgroup float *q [[threadgroup(2)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  const uint row = tgpig.x;
  const uint tile = tgpig.y;
  const uint seq = row / heads;
  const uint kv_head = (row % heads) / (heads / kv_heads);
  const uint context = context_lens[seq];
  const uint first = (window > 0 && context > window) ? context - window : 0;
  const uint lo = first + tile * RELATIVE_ATTENTION_THREADS;
  const uint keys =
      lo < context ? min((uint)RELATIVE_ATTENTION_THREADS, context - lo) : 0;
  device float *partial = partials + ((ulong)row * tiles + tile) * (head_dim + 2);
  const device uint *table = block_tables + (ulong)seq * max_blocks;
  // cache layout: [blocks, kv_heads, block_size, head_dim]
  const ulong block_elems = (ulong)kv_heads * block_size * head_dim;
  const ulong head_offset = (ulong)kv_head * block_size * head_dim;

  if (tid < head_dim) {
    q[tid] = float(query[(ulong)row * head_dim + tid]) * scale;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float value = -FLT_MAX;
  if (tid < keys) {
    const uint key = lo + tid;
    const device T *src = key_cache + table[key / block_size] * block_elems +
                          head_offset + (ulong)(key % block_size) * head_dim;
    value = 0.0f;
    for (uint dim = 0; dim < head_dim; ++dim) {
      value += q[dim] * float(src[dim]);
    }
    const uint distance = context - 1 - key;
    if (distance < extent) {
      value += rel[(ulong)row * extent + distance];
    }
  }
  const float maximum = relative_attention_reduce_max(shared, tid, value);
  const float weight = tid < keys ? exp(value - maximum) : 0.0f;
  weights[tid] = weight;
  const float total = relative_attention_reduce_sum(shared, tid, weight);
  if (tid == 0) {
    partial[0] = maximum;
    partial[1] = total;
  }

  // each output dim is summed by `parts` threads over interleaved keys
  const uint parts = RELATIVE_ATTENTION_THREADS / head_dim;
  const uint dim = tid % head_dim;
  float acc = 0.0f;
  if (tid < parts * head_dim) {
    for (uint i = tid / head_dim; i < keys; i += parts) {
      const uint key = lo + i;
      acc += weights[i] *
             float(value_cache[table[key / block_size] * block_elems +
                               head_offset +
                               (ulong)(key % block_size) * head_dim + dim]);
    }
  }
  shared[tid] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < head_dim) {
    float sum = 0.0f;
    for (uint part = 0; part < parts; ++part) {
      sum += shared[part * head_dim + tid];
    }
    partial[2 + tid] = sum;
  }
}

// One threadgroup per (sequence, head): folds the tile partials and the sink into the final output.
template <typename T>
[[kernel]] void paged_relative_sink_combine(
    const device float *partials [[buffer(0)]],
    const device float *sinks [[buffer(1)]], device T *out [[buffer(2)]],
    constant uint &head_dim [[buffer(3)]], constant uint &tiles [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint ntg [[threads_per_threadgroup]]) {
  const uint stride = head_dim + 2;
  const device float *partial = partials + (ulong)row * tiles * stride;
  const float sink = sinks[row];
  float maximum = sink;
  for (uint tile = 0; tile < tiles; ++tile) {
    maximum = max(maximum, partial[tile * stride]);
  }
  float total = exp(sink - maximum);
  for (uint tile = 0; tile < tiles; ++tile) {
    total += partial[tile * stride + 1] * exp(partial[tile * stride] - maximum);
  }
  for (uint dim = tid; dim < head_dim; dim += ntg) {
    float sum = 0.0f;
    for (uint tile = 0; tile < tiles; ++tile) {
      const device float *src = partial + tile * stride;
      if (src[1] > 0.0f) {
        sum += src[2 + dim] * exp(src[0] - maximum);
      }
    }
    out[(ulong)row * head_dim + dim] = T(sum / total);
  }
}

#define instantiate_relative_attention(type)                                   \
  template [[host_name("relative_sink_softmax_" #type)]] [[kernel]] void       \
  relative_sink_softmax<type>(                                                 \
      const device type *logits [[buffer(0)]],                                 \
      const device float *rel [[buffer(1)]],                                   \
      const device float *sinks [[buffer(2)]], device type *out [[buffer(3)]], \
      constant uint &queries [[buffer(4)]], constant uint &keys [[buffer(5)]], \
      constant uint &extent [[buffer(6)]], constant uint &window [[buffer(7)]], \
      constant uint &first_distance [[buffer(8)]],                             \
      constant float &scale [[buffer(9)]],                                     \
      threadgroup float *shared [[threadgroup(0)]],                            \
      uint row [[threadgroup_position_in_grid]],                               \
      uint tid [[thread_position_in_threadgroup]]);                            \
  template [[host_name("paged_relative_sink_tile_" #type)]] [[kernel]] void    \
  paged_relative_sink_tile<type>(                                              \
      const device type *query [[buffer(0)]],                                  \
      const device type *key_cache [[buffer(1)]],                              \
      const device type *value_cache [[buffer(2)]],                            \
      const device uint *block_tables [[buffer(3)]],                           \
      const device uint *context_lens [[buffer(4)]],                           \
      const device float *rel [[buffer(5)]],                                   \
      device float *partials [[buffer(6)]],                                    \
      constant uint &heads [[buffer(7)]],                                      \
      constant uint &kv_heads [[buffer(8)]],                                   \
      constant uint &head_dim [[buffer(9)]],                                   \
      constant uint &block_size [[buffer(10)]],                                \
      constant uint &max_blocks [[buffer(11)]],                                \
      constant uint &extent [[buffer(12)]],                                    \
      constant uint &window [[buffer(13)]],                                    \
      constant uint &tiles [[buffer(14)]],                                     \
      constant float &scale [[buffer(15)]],                                    \
      threadgroup float *shared [[threadgroup(0)]],                            \
      threadgroup float *weights [[threadgroup(1)]],                           \
      threadgroup float *q [[threadgroup(2)]],                                 \
      uint3 tgpig [[threadgroup_position_in_grid]],                            \
      uint tid [[thread_position_in_threadgroup]]);                            \
  template [[host_name("paged_relative_sink_combine_" #type)]] [[kernel]] void \
  paged_relative_sink_combine<type>(                                           \
      const device float *partials [[buffer(0)]],                              \
      const device float *sinks [[buffer(1)]], device type *out [[buffer(2)]], \
      constant uint &head_dim [[buffer(3)]],                                   \
      constant uint &tiles [[buffer(4)]],                                      \
      uint row [[threadgroup_position_in_grid]],                               \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint ntg [[threads_per_threadgroup]]);

instantiate_relative_attention(float);
instantiate_relative_attention(half);
#if __METAL_VERSION__ >= 310
instantiate_relative_attention(bfloat);
#endif
