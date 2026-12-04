#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <stdint.h>

#define RELATIVE_ATTENTION_THREADS 256

struct RelativeAttentionParams {
  int queries;
  int keys;
  int extent;
  // 0 means unbounded
  int window;
  // distance from the first query to the first key
  int first_distance;
  float scale;
};

template <typename T> static __device__ __forceinline__ float load(T value);
template <> __device__ __forceinline__ float load<float>(float value) {
  return value;
}
template <> __device__ __forceinline__ float load<__half>(__half value) {
  return __half2float(value);
}
template <>
__device__ __forceinline__ float load<__nv_bfloat16>(__nv_bfloat16 value) {
  return __bfloat162float(value);
}

template <typename Op>
static __device__ __forceinline__ float block_reduce(float *shared, float value,
                                                     Op op) {
  const int tid = threadIdx.x;
  shared[tid] = value;
  __syncthreads();
  for (int stride = RELATIVE_ATTENTION_THREADS / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      shared[tid] = op(shared[tid], shared[tid + stride]);
    }
    __syncthreads();
  }
  const float out = shared[0];
  __syncthreads();
  return out;
}

// One block per query row: softmax over its causal window with a distance bias and a sink logit.
template <typename T>
__global__ void relative_sink_softmax_kernel(const T *__restrict__ logits,
                                             const float *__restrict__ rel,
                                             const float *__restrict__ sinks,
                                             T *__restrict__ out,
                                             const RelativeAttentionParams p) {
  __shared__ float shared[RELATIVE_ATTENTION_THREADS];
  const int64_t row = blockIdx.x;
  const int tid = threadIdx.x;
  const int self = p.first_distance + (int)(row % p.queries);
  const T *in = logits + row * p.keys;
  const float *bias = rel + row * p.extent;
  T *dst = out + row * p.keys;
  const int hi = min(p.keys - 1, self);
  const int lo = p.window > 0 ? max(0, self - p.window + 1) : 0;

  float local_max = -FLT_MAX;
  for (int key = lo + tid; key <= hi; key += RELATIVE_ATTENTION_THREADS) {
    const int distance = self - key;
    float value = load(in[key]) * p.scale;
    if (distance < p.extent) {
      value += bias[distance];
    }
    local_max = fmaxf(local_max, value);
  }
  const float sink = sinks[row];
  const float maximum = fmaxf(
      sink, block_reduce(shared, local_max,
                         [](float a, float b) { return fmaxf(a, b); }));

  float local_sum = 0.0f;
  for (int key = lo + tid; key <= hi; key += RELATIVE_ATTENTION_THREADS) {
    const int distance = self - key;
    float value = load(in[key]) * p.scale;
    if (distance < p.extent) {
      value += bias[distance];
    }
    local_sum += __expf(value - maximum);
  }
  const float total =
      __expf(sink - maximum) +
      block_reduce(shared, local_sum, [](float a, float b) { return a + b; });
  const float inv_total = 1.0f / total;

  for (int key = tid; key < p.keys; key += RELATIVE_ATTENTION_THREADS) {
    float prob = 0.0f;
    if (key >= lo && key <= hi) {
      const int distance = self - key;
      float value = load(in[key]) * p.scale;
      if (distance < p.extent) {
        value += bias[distance];
      }
      prob = __expf(value - maximum) * inv_total;
    }
    dst[key] = T(prob);
  }
}

// dtype: 0 = f32, 1 = f16, 2 = bf16
extern "C" int launch_relative_sink_softmax(const void *logits,
                                            const float *rel,
                                            const float *sinks, void *out,
                                            int64_t rows, int queries,
                                            int keys, int extent, int window,
                                            int first_distance, float scale,
                                            int dtype, cudaStream_t stream) {
  const RelativeAttentionParams p = {queries, keys,           extent,
                                     window,  first_distance, scale};
  const dim3 grid((unsigned int)rows);
  if (dtype == 0) {
    relative_sink_softmax_kernel<<<grid, RELATIVE_ATTENTION_THREADS, 0,
                                   stream>>>((const float *)logits, rel, sinks,
                                             (float *)out, p);
  } else if (dtype == 1) {
    relative_sink_softmax_kernel<<<grid, RELATIVE_ATTENTION_THREADS, 0,
                                   stream>>>((const __half *)logits, rel,
                                             sinks, (__half *)out, p);
  } else {
    relative_sink_softmax_kernel<<<grid, RELATIVE_ATTENTION_THREADS, 0,
                                   stream>>>((const __nv_bfloat16 *)logits,
                                             rel, sinks, (__nv_bfloat16 *)out,
                                             p);
  }
  return (int)cudaGetLastError();
}

struct PagedRelativeDecodeParams {
  int heads;
  int kv_heads;
  int head_dim;
  int block_size;
  // key elements packed per cache chunk
  int x;
  int max_blocks;
  int extent;
  // 0 means unbounded
  int window;
  // key tiles per query row
  int tiles;
  float scale;
};

// One block per (sequence, head, key tile): unnormalized partial attention for a single query at
// the end of its paged context. Writes [max logit, weight sum, weighted values] per tile.
template <typename T>
__global__ void paged_relative_sink_tile_kernel(
    const T *__restrict__ query, const T *__restrict__ key_cache,
    const T *__restrict__ value_cache, const uint32_t *__restrict__ block_tables,
    const uint32_t *__restrict__ context_lens, const float *__restrict__ rel,
    float *__restrict__ partials, const PagedRelativeDecodeParams p) {
  __shared__ float shared[RELATIVE_ATTENTION_THREADS];
  __shared__ float weights[RELATIVE_ATTENTION_THREADS];
  __shared__ float q[RELATIVE_ATTENTION_THREADS];
  const int64_t row = blockIdx.x;
  const int tile = blockIdx.y;
  const int tid = threadIdx.x;
  const int64_t seq = row / p.heads;
  const int64_t kv_head = (row % p.heads) / (p.heads / p.kv_heads);
  const int context = (int)context_lens[seq];
  const int lo = (p.window > 0 ? max(0, context - p.window) : 0) +
                 tile * RELATIVE_ATTENTION_THREADS;
  const int keys = min(RELATIVE_ATTENTION_THREADS, context - lo);
  float *partial = partials + (row * p.tiles + tile) * (p.head_dim + 2);
  if (keys <= 0) {
    if (tid == 0) {
      partial[0] = -FLT_MAX;
      partial[1] = 0.0f;
    }
    return;
  }
  const uint32_t *table = block_tables + seq * p.max_blocks;
  const int chunks = p.head_dim / p.x;
  const int64_t key_block = (int64_t)p.kv_heads * chunks * p.block_size * p.x;
  const int64_t value_block = (int64_t)p.kv_heads * p.head_dim * p.block_size;

  if (tid < p.head_dim) {
    q[tid] = load(query[row * p.head_dim + tid]) * p.scale;
  }
  __syncthreads();

  float value = -FLT_MAX;
  if (tid < keys) {
    const int key = lo + tid;
    const T *base = key_cache + table[key / p.block_size] * key_block +
                    kv_head * chunks * p.block_size * p.x +
                    (key % p.block_size) * p.x;
    value = 0.0f;
    for (int chunk = 0; chunk < chunks; ++chunk) {
      const T *src = base + (int64_t)chunk * p.block_size * p.x;
      for (int j = 0; j < p.x; ++j) {
        value += q[chunk * p.x + j] * load(src[j]);
      }
    }
    const int distance = context - 1 - key;
    if (distance < p.extent) {
      value += rel[row * p.extent + distance];
    }
  }
  const float maximum = block_reduce(
      shared, value, [](float a, float b) { return fmaxf(a, b); });
  const float weight = tid < keys ? __expf(value - maximum) : 0.0f;
  weights[tid] = weight;
  const float total =
      block_reduce(shared, weight, [](float a, float b) { return a + b; });
  if (tid == 0) {
    partial[0] = maximum;
    partial[1] = total;
  }

  // each output dim is summed by `parts` threads over interleaved keys
  const int parts = RELATIVE_ATTENTION_THREADS / p.head_dim;
  const int dim = tid % p.head_dim;
  float acc = 0.0f;
  if (tid < parts * p.head_dim) {
    for (int i = tid / p.head_dim; i < keys; i += parts) {
      const int key = lo + i;
      acc += weights[i] *
             load(value_cache[table[key / p.block_size] * value_block +
                              (kv_head * p.head_dim + dim) * p.block_size +
                              key % p.block_size]);
    }
  }
  shared[tid] = acc;
  __syncthreads();
  if (tid < p.head_dim) {
    float sum = 0.0f;
    for (int part = 0; part < parts; ++part) {
      sum += shared[part * p.head_dim + tid];
    }
    partial[2 + tid] = sum;
  }
}

// One block per (sequence, head): folds the tile partials and the sink into the final output.
template <typename T>
__global__ void paged_relative_sink_combine_kernel(
    const float *__restrict__ partials, const float *__restrict__ sinks,
    T *__restrict__ out, const PagedRelativeDecodeParams p) {
  const int64_t row = blockIdx.x;
  const int stride = p.head_dim + 2;
  const float *partial = partials + row * p.tiles * stride;
  const float sink = sinks[row];
  float maximum = sink;
  for (int tile = 0; tile < p.tiles; ++tile) {
    maximum = fmaxf(maximum, partial[tile * stride]);
  }
  float total = __expf(sink - maximum);
  for (int tile = 0; tile < p.tiles; ++tile) {
    total += partial[tile * stride + 1] *
             __expf(partial[tile * stride] - maximum);
  }
  for (int dim = threadIdx.x; dim < p.head_dim; dim += blockDim.x) {
    float sum = 0.0f;
    for (int tile = 0; tile < p.tiles; ++tile) {
      const float *src = partial + tile * stride;
      if (src[1] > 0.0f) {
        sum += src[2 + dim] * __expf(src[0] - maximum);
      }
    }
    out[row * p.head_dim + dim] = T(sum / total);
  }
}

template <typename T>
static void launch_paged_decode(const void *query, const void *key_cache,
                                const void *value_cache,
                                const uint32_t *block_tables,
                                const uint32_t *context_lens, const float *rel,
                                const float *sinks, float *partials, void *out,
                                int64_t rows, PagedRelativeDecodeParams p,
                                cudaStream_t stream) {
  const dim3 grid((unsigned int)rows, (unsigned int)p.tiles);
  paged_relative_sink_tile_kernel<<<grid, RELATIVE_ATTENTION_THREADS, 0,
                                    stream>>>(
      (const T *)query, (const T *)key_cache, (const T *)value_cache,
      block_tables, context_lens, rel, partials, p);
  paged_relative_sink_combine_kernel<<<(unsigned int)rows, p.head_dim, 0,
                                       stream>>>(partials, sinks, (T *)out, p);
}

// dtype: 0 = f32, 1 = f16, 2 = bf16
extern "C" int launch_paged_relative_sink_decode(
    const void *query, const void *key_cache, const void *value_cache,
    const uint32_t *block_tables, const uint32_t *context_lens,
    const float *rel, const float *sinks, float *partials, void *out,
    int64_t rows, PagedRelativeDecodeParams p, int dtype,
    cudaStream_t stream) {
  if (dtype == 0) {
    launch_paged_decode<float>(query, key_cache, value_cache, block_tables,
                               context_lens, rel, sinks, partials, out, rows, p,
                               stream);
  } else if (dtype == 1) {
    launch_paged_decode<__half>(query, key_cache, value_cache, block_tables,
                                context_lens, rel, sinks, partials, out, rows,
                                p, stream);
  } else {
    launch_paged_decode<__nv_bfloat16>(query, key_cache, value_cache,
                                       block_tables, context_lens, rel, sinks,
                                       partials, out, rows, p, stream);
  }
  return (int)cudaGetLastError();
}
