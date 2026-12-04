#include <cuda_runtime.h>
#include <stdint.h>

#define L2_CLIP_THREADS 128

// One block per row: scales the row so its L2 norm is at most threshold.
__global__ void l2_clip_kernel(const float *__restrict__ xs,
                               float *__restrict__ out, const int cols,
                               const float threshold, const float eps) {
  __shared__ float sums[L2_CLIP_THREADS];
  const int tid = threadIdx.x;
  const float *row = xs + (int64_t)blockIdx.x * cols;
  float acc = 0.0f;
  for (int c = tid; c < cols; c += L2_CLIP_THREADS) {
    acc += row[c] * row[c];
  }
  sums[tid] = acc;
  __syncthreads();
  for (int width = L2_CLIP_THREADS / 2; width > 0; width >>= 1) {
    if (tid < width) {
      sums[tid] += sums[tid + width];
    }
    __syncthreads();
  }
  const float factor = fminf(threshold / (sqrtf(sums[0]) + eps), 1.0f);
  float *dst = out + (int64_t)blockIdx.x * cols;
  for (int c = tid; c < cols; c += L2_CLIP_THREADS) {
    dst[c] = row[c] * factor;
  }
}

extern "C" int launch_l2_clip(const float *xs, float *out, int64_t rows,
                              int cols, float threshold, float eps,
                              cudaStream_t stream) {
  l2_clip_kernel<<<(unsigned int)rows, L2_CLIP_THREADS, 0, stream>>>(
      xs, out, cols, threshold, eps);
  return (int)cudaGetLastError();
}
