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
