#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define QUERY_MIX_THREADS 256
#define QUERY_MIX_MAX_SOURCES 16

// One block per (row, query). The sources are n_sources rows of `sources`, then the RMS normalized `partial` row.
__global__ void query_mix_kernel(const float *__restrict__ sources,
                                 const float *__restrict__ partial,
                                 const float *__restrict__ queries,
                                 float *__restrict__ out, const int n_sources,
                                 const int n_queries, const int hidden,
                                 const float scale, const float eps) {
  // Slot n_sources is the partial dot, the slot after it the partial sum of squares.
  __shared__ float dots[(QUERY_MIX_MAX_SOURCES + 1) * QUERY_MIX_THREADS];
  const int tid = threadIdx.x;
  const int64_t row = blockIdx.x / n_queries;
  const float *src = sources + row * n_sources * hidden;
  const float *part = partial + row * hidden;
  const float *query = queries + (int64_t)(blockIdx.x % n_queries) * hidden;

  float acc[QUERY_MIX_MAX_SOURCES + 1];
  for (int s = 0; s < n_sources + 2; ++s) {
    acc[s] = 0.0f;
  }
  for (int c = tid; c < hidden; c += QUERY_MIX_THREADS) {
    const float q = query[c];
    for (int s = 0; s < n_sources; ++s) {
      acc[s] += src[(int64_t)s * hidden + c] * q;
    }
    acc[n_sources] += part[c] * q;
    acc[n_sources + 1] += part[c] * part[c];
  }
  for (int s = 0; s < n_sources + 2; ++s) {
    dots[s * QUERY_MIX_THREADS + tid] = acc[s];
  }
  __syncthreads();
  for (int width = QUERY_MIX_THREADS / 2; width > 0; width >>= 1) {
    if (tid < width) {
      for (int s = 0; s < n_sources + 2; ++s) {
        dots[s * QUERY_MIX_THREADS + tid] +=
            dots[s * QUERY_MIX_THREADS + tid + width];
      }
    }
    __syncthreads();
  }

  const float partial_scale =
      rsqrtf(dots[(n_sources + 1) * QUERY_MIX_THREADS] / hidden + eps);
  float peak = -INFINITY;
  for (int s = 0; s <= n_sources; ++s) {
    acc[s] = dots[s * QUERY_MIX_THREADS] * scale;
    if (s == n_sources) {
      acc[s] *= partial_scale;
    }
    peak = fmaxf(peak, acc[s]);
  }
  float total = 0.0f;
  for (int s = 0; s <= n_sources; ++s) {
    acc[s] = expf(acc[s] - peak);
    total += acc[s];
  }
  for (int s = 0; s <= n_sources; ++s) {
    acc[s] /= total;
  }
  const float partial_weight = acc[n_sources] * partial_scale;
  float *dst = out + (int64_t)blockIdx.x * hidden;
  for (int c = tid; c < hidden; c += QUERY_MIX_THREADS) {
    float mixed = partial_weight * part[c];
    for (int s = 0; s < n_sources; ++s) {
      mixed += acc[s] * src[(int64_t)s * hidden + c];
    }
    dst[c] = mixed;
  }
}

extern "C" int launch_query_mix(const float *sources, const float *partial,
                                const float *queries, float *out, int64_t rows,
                                int n_sources, int n_queries, int hidden,
                                float scale, float eps, cudaStream_t stream) {
  query_mix_kernel<<<(unsigned int)(rows * n_queries), QUERY_MIX_THREADS, 0,
                     stream>>>(sources, partial, queries, out, n_sources,
                               n_queries, hidden, scale, eps);
  return (int)cudaGetLastError();
}
