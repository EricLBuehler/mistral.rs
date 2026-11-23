#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define MESSAGE_GATE_DOWN_THREADS 256
#define MESSAGE_GATE_EXPAND_THREADS 64

// One block per (down row, token row) so the weight reads spread over many SMs.
__global__ void message_gate_down_kernel(const float *__restrict__ hidden,
                                         const float *__restrict__ message,
                                         const float *__restrict__ weights,
                                         float *__restrict__ low,
                                         const int width, const int rank,
                                         const float eps) {
  __shared__ float sums[4 * MESSAGE_GATE_DOWN_THREADS];
  const int tid = threadIdx.x;
  const float *h = hidden + (int64_t)blockIdx.y * width;
  const float *m = message + (int64_t)blockIdx.y * width;
  const float *down = weights + (int64_t)blockIdx.x * 2 * width;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int c = tid; c < width; c += MESSAGE_GATE_DOWN_THREADS) {
    acc[0] += h[c] * h[c];
    acc[1] += m[c] * m[c];
    acc[2] += down[c] * h[c];
    acc[3] += down[width + c] * m[c];
  }
  for (int s = 0; s < 4; ++s) {
    sums[s * MESSAGE_GATE_DOWN_THREADS + tid] = acc[s];
  }
  __syncthreads();
  for (int span = MESSAGE_GATE_DOWN_THREADS / 2; span > 0; span >>= 1) {
    if (tid < span) {
      for (int s = 0; s < 4; ++s) {
        sums[s * MESSAGE_GATE_DOWN_THREADS + tid] +=
            sums[s * MESSAGE_GATE_DOWN_THREADS + tid + span];
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    const float hidden_scale = rsqrtf(sums[0] / width + eps);
    const float message_scale =
        rsqrtf(sums[MESSAGE_GATE_DOWN_THREADS] / width + eps);
    low[(int64_t)blockIdx.y * rank + blockIdx.x] =
        sums[2 * MESSAGE_GATE_DOWN_THREADS] * hidden_scale +
        sums[3 * MESSAGE_GATE_DOWN_THREADS] * message_scale;
  }
}

// Rows of weights[1] hold width forget columns followed by width gain columns.
__global__ void message_gate_expand_kernel(const float *__restrict__ hidden,
                                           const float *__restrict__ message,
                                           const float *__restrict__ weights,
                                           const float *__restrict__ low,
                                           float *__restrict__ out,
                                           const int width, const int rank) {
  const int c = blockIdx.x * MESSAGE_GATE_EXPAND_THREADS + threadIdx.x;
  if (c >= width) {
    return;
  }
  const float *expand = weights + (int64_t)rank * 2 * width;
  const float *row_low = low + (int64_t)blockIdx.y * rank;
  float forget = 0.0f;
  float gain = 0.0f;
  for (int r = 0; r < rank; ++r) {
    forget += row_low[r] * expand[(int64_t)r * 2 * width + c];
    gain += row_low[r] * expand[(int64_t)r * 2 * width + width + c];
  }
  const int64_t at = (int64_t)blockIdx.y * width + c;
  out[at] = hidden[at] - tanhf(forget) * hidden[at] + tanhf(gain) * message[at];
}

// low is scratch for rows * rank floats.
extern "C" int launch_message_gate(const float *hidden, const float *message,
                                   const float *weights, float *low,
                                   float *out, int64_t rows, int width,
                                   int rank, float eps, cudaStream_t stream) {
  const dim3 down_grid((unsigned int)rank, (unsigned int)rows);
  message_gate_down_kernel<<<down_grid, MESSAGE_GATE_DOWN_THREADS, 0, stream>>>(
      hidden, message, weights, low, width, rank, eps);
  const dim3 expand_grid((unsigned int)((width + MESSAGE_GATE_EXPAND_THREADS - 1) /
                                        MESSAGE_GATE_EXPAND_THREADS),
                         (unsigned int)rows);
  message_gate_expand_kernel<<<expand_grid, MESSAGE_GATE_EXPAND_THREADS, 0,
                               stream>>>(hidden, message, weights, low, out,
                                         width, rank);
  return (int)cudaGetLastError();
}
