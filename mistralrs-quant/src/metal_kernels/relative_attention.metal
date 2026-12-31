#include <metal_simdgroup_matrix>
#include <metal_stdlib>
using namespace metal;

#define RELATIVE_ATTENTION_THREADS 256
#define PAGED_RELATIVE_PREFILL_THREADS 128
#define PAGED_RELATIVE_PREFILL_ROWS 32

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
    uint3 tpitg3 [[thread_position_in_threadgroup]]) {
  const uint tid = tpitg3.x;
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
      uint3 tpitg3 [[thread_position_in_threadgroup]]);                        \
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

struct PagedRelativePrefillParams {
  uint heads;
  uint kv_heads;
  uint block_size;
  uint table_stride;
  uint block_rows;
  uint extent;
  uint window;
  uint has_sinks;
  float scale;
};

// Each lane of a simdgroup holds two adjacent columns of one row of an 8x8 matrix.
inline __attribute__((always_inline)) float2
paged_relative_prefill_mma(float2 a, float2 b, float2 c) {
  simdgroup_float8x8 am;
  simdgroup_float8x8 bm;
  simdgroup_float8x8 cm;
  reinterpret_cast<thread float2 &>(am.thread_elements()) = a;
  reinterpret_cast<thread float2 &>(bm.thread_elements()) = b;
  reinterpret_cast<thread float2 &>(cm.thread_elements()) = c;
  simdgroup_multiply_accumulate(cm, am, bm, cm);
  return reinterpret_cast<thread float2 &>(cm.thread_elements());
}

template <typename T>
inline __attribute__((always_inline)) float2
paged_relative_prefill_pair(const threadgroup T *data) {
  float2 result;
  result[0] = float(data[0]);
  result[1] = float(data[1]);
  return result;
}

inline __attribute__((always_inline)) ulong
paged_relative_prefill_head_row(constant PagedRelativePrefillParams &p,
                                uint first_token, uint kv_head, uint row) {
  const uint group_heads = p.heads / p.kv_heads;
  return ulong(first_token + row / group_heads) * p.heads +
         kv_head * group_heads + row % group_heads;
}

#define PAGED_RELATIVE_PREFILL_ARGS(type)                                      \
  constant PagedRelativePrefillParams &p [[buffer(0)]],                        \
      const device type *query [[buffer(1)]],                                  \
      const device type *key_cache [[buffer(2)]],                              \
      const device type *value_cache [[buffer(3)]],                            \
      const device uint *block_tables [[buffer(4)]],                           \
      const device int *plan [[buffer(5)]],                                    \
      const device float *rel [[buffer(6)]],                                   \
      const device float *sinks [[buffer(7)]],                                 \
      device type *out [[buffer(8)]],                                          \
      uint3 group [[threadgroup_position_in_grid]],                            \
      ushort lane [[thread_index_in_simdgroup]],                               \
      ushort tid [[thread_index_in_threadgroup]]

// Grid (plan blocks * tiles, kv heads): a threadgroup owns 32 (query, query head) rows of one plan block and
// walks its paged keys 16 at a time with an online softmax. Caches are [blocks, kv_heads, block_size, D].
template <typename T, ushort D>
[[max_total_threads_per_threadgroup(PAGED_RELATIVE_PREFILL_THREADS)]]
kernel void paged_relative_prefill(PAGED_RELATIVE_PREFILL_ARGS(T)) {
  constexpr ushort WIDTH = 32;
  constexpr ushort TILE = 8;
  constexpr ushort ROWS = PAGED_RELATIVE_PREFILL_ROWS;
  constexpr ushort KEYS = 16;
  constexpr ushort KEY_TILES = KEYS / TILE;
  constexpr ushort STRIDE = D + 16 / sizeof(T);
  constexpr ushort KEY_STRIDE = KEYS + 16 / sizeof(T);
  constexpr ushort KV_ELEMENTS =
      D * KEY_STRIDE > KEYS * STRIDE ? D * KEY_STRIDE : KEYS * STRIDE;
  constexpr ushort FRAGMENTS = D / TILE;
  constexpr ushort ROW_THREADS = PAGED_RELATIVE_PREFILL_THREADS / ROWS;
  constexpr ushort KEY_THREADS = PAGED_RELATIVE_PREFILL_THREADS / KEYS;
  constexpr ushort QUERY_READS = D / ROW_THREADS;
  constexpr ushort CACHE_READS = D / KEY_THREADS;
  threadgroup T kvs[KV_ELEMENTS];
  threadgroup T queries[ROWS * STRIDE];
  float2 output[FRAGMENTS];

  const ushort sg = tid / WIDTH;
  const ushort fragment_row = ((lane / 4) & 4) + ((lane / 2) % 4);
  const ushort fragment_col = (((lane / 4) & 2) * 2) + (lane % 2) * 2;
  const uint group_heads = p.heads / p.kv_heads;
  const uint tiles = p.block_rows / ROWS;
  // plan row: [first token, queries, first position, sequence]
  const device int *block = plan + ulong(group.x / tiles) * 4;
  const uint first_row = (group.x % tiles) * ROWS;
  const uint kv_head = group.y;
  const uint first_token = uint(block[0]);
  const uint count = uint(block[1]);
  const uint first_position = uint(block[2]);
  const uint first_query = first_row / group_heads;
  if (first_query >= count) {
    return;
  }
  const uint last_query = min(count - 1, (first_row + ROWS - 1) / group_heads);
  const uint span_first = first_position + first_query;
  const uint end_key = first_position + last_query + 1;
  // keys older than the window of the tile's first query are never read
  const uint first_key = (p.window > 0 && span_first + 1 > p.window)
                             ? span_first + 1 - p.window
                             : 0;

  const uint row = first_row + sg * TILE + fragment_row;
  const bool row_valid = row / group_heads < count;
  const uint position = first_position + row / group_heads;
  const ulong head_row =
      paged_relative_prefill_head_row(p, first_token, kv_head, row);

  const ushort load_row = tid / ROW_THREADS;
  const ushort load_col = (tid % ROW_THREADS) * QUERY_READS;
  if ((first_row + load_row) / group_heads < count) {
    const device T *src = query +
                          paged_relative_prefill_head_row(
                              p, first_token, kv_head, first_row + load_row) *
                              D +
                          load_col;
#pragma clang loop unroll(full)
    for (ushort j = 0; j < QUERY_READS; ++j) {
      queries[load_row * STRIDE + load_col + j] = src[j];
    }
  } else {
#pragma clang loop unroll(full)
    for (ushort j = 0; j < QUERY_READS; ++j) {
      queries[load_row * STRIDE + load_col + j] = T(0);
    }
  }

#pragma clang loop unroll(full)
  for (ushort frag = 0; frag < FRAGMENTS; ++frag) {
    output[frag] = float2(0);
  }
  float maximum = -INFINITY;
  float denominator = 0.0f;
  if (p.has_sinks != 0 && row_valid) {
    maximum = sinks[head_row];
    denominator = 1.0f;
  }

  const device uint *table =
      block_tables + ulong(uint(block[3])) * p.table_stride;
  const device float *bias = rel + head_row * p.extent;
  const ushort cache_row = tid / KEY_THREADS;
  const ushort cache_col = (tid % KEY_THREADS) * CACHE_READS;
  for (uint key = first_key / KEYS * KEYS; key < end_key; key += KEYS) {
    const uint token = key + cache_row;
    const bool cached = token >= first_key && token < end_key;
    ulong base = 0;
    if (cached) {
      base = ((ulong(table[token / p.block_size]) * p.kv_heads + kv_head) *
                  p.block_size +
              token % p.block_size) *
                 D +
             cache_col;
    }
#pragma clang loop unroll(full)
    for (ushort j = 0; j < CACHE_READS; ++j) {
      kvs[(cache_col + j) * KEY_STRIDE + cache_row] =
          cached ? key_cache[base + j] : T(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 dots[KEY_TILES];
#pragma clang loop unroll(full)
    for (ushort kt = 0; kt < KEY_TILES; ++kt) {
      dots[kt] = float2(0);
    }
#pragma clang loop unroll(full)
    for (ushort dim = 0; dim < D; dim += TILE) {
      simdgroup_barrier(mem_flags::mem_none);
      const float2 qm = paged_relative_prefill_pair(
          queries + (sg * TILE + fragment_row) * STRIDE + dim + fragment_col);
      float2 km[KEY_TILES];
#pragma clang loop unroll(full)
      for (ushort kt = 0; kt < KEY_TILES; ++kt) {
        km[kt] = paged_relative_prefill_pair(
            kvs + (dim + fragment_row) * KEY_STRIDE + kt * TILE + fragment_col);
      }
      simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
      for (ushort kt = 0; kt < KEY_TILES; ++kt) {
        dots[kt] = paged_relative_prefill_mma(qm, km[kt], dots[kt]);
      }
    }

    float tile_maximum = -INFINITY;
#pragma clang loop unroll(full)
    for (ushort kt = 0; kt < KEY_TILES; ++kt) {
#pragma clang loop unroll(full)
      for (ushort element = 0; element < 2; ++element) {
        const uint attended = key + kt * TILE + fragment_col + element;
        float score = -INFINITY;
        if (row_valid && attended <= position &&
            (p.window == 0 || position - attended < p.window)) {
          const uint distance = position - attended;
          score = dots[kt][element] * p.scale;
          if (distance < p.extent) {
            score += bias[distance];
          }
        }
        dots[kt][element] = score;
        tile_maximum = max(tile_maximum, score);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
    for (ushort j = 0; j < CACHE_READS; ++j) {
      kvs[cache_row * STRIDE + cache_col + j] =
          cached ? value_cache[base + j] : T(0);
    }
    // lanes differing by 1 or 8 hold the same matrix row
    tile_maximum = max(tile_maximum, simd_shuffle_xor(tile_maximum, ushort(1)));
    tile_maximum = max(tile_maximum, simd_shuffle_xor(tile_maximum, ushort(8)));
    const float next_maximum = max(maximum, tile_maximum);
    const float alpha =
        maximum == -INFINITY ? 0.0f : exp(maximum - next_maximum);
    float tile_sum = 0.0f;
#pragma clang loop unroll(full)
    for (ushort kt = 0; kt < KEY_TILES; ++kt) {
#pragma clang loop unroll(full)
      for (ushort element = 0; element < 2; ++element) {
        const float score = dots[kt][element];
        const float probability =
            score == -INFINITY ? 0.0f : exp(score - next_maximum);
        dots[kt][element] = probability;
        tile_sum += probability;
      }
    }
    tile_sum += simd_shuffle_xor(tile_sum, ushort(1));
    tile_sum += simd_shuffle_xor(tile_sum, ushort(8));
    maximum = next_maximum;
    denominator = denominator * alpha + tile_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
    for (ushort frag = 0; frag < FRAGMENTS; ++frag) {
      output[frag][0] *= alpha;
      output[frag][1] *= alpha;
#pragma clang loop unroll(full)
      for (ushort kt = 0; kt < KEY_TILES; ++kt) {
        simdgroup_barrier(mem_flags::mem_none);
        const float2 vm = paged_relative_prefill_pair(
            kvs + (kt * TILE + fragment_row) * STRIDE + frag * TILE +
            fragment_col);
        simdgroup_barrier(mem_flags::mem_none);
        output[frag] = paged_relative_prefill_mma(dots[kt], vm, output[frag]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (row_valid) {
    device T *dst = out + head_row * D + fragment_col;
    const float inverse = 1.0f / denominator;
#pragma clang loop unroll(full)
    for (ushort frag = 0; frag < FRAGMENTS; ++frag) {
      dst[frag * TILE] = T(output[frag][0] * inverse);
      dst[frag * TILE + 1] = T(output[frag][1] * inverse);
    }
  }
}

#define instantiate_paged_relative_prefill(type, dim)                          \
  template [[host_name("paged_relative_prefill_" #type "_" #dim)]] kernel void \
      paged_relative_prefill<type, dim>(PAGED_RELATIVE_PREFILL_ARGS(type));

instantiate_paged_relative_prefill(float, 64);
instantiate_paged_relative_prefill(float, 128);
instantiate_paged_relative_prefill(half, 64);
instantiate_paged_relative_prefill(half, 128);
#if __METAL_VERSION__ >= 310
instantiate_paged_relative_prefill(bfloat, 64);
instantiate_paged_relative_prefill(bfloat, 128);
#endif
