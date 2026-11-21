#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define SOFTCAP_SWIGLU_THREADS 256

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

// out = softcap(gate) * sigmoid(gate) * softcap(up); width 0 means rows alternate gate, up,
// otherwise each row holds `width` gates followed by `width` ups.
template <typename T>
__global__ void softcap_swiglu_kernel(const T *__restrict__ gate_up,
                                      T *__restrict__ out, const int64_t n,
                                      const int64_t width,
                                      const float gate_cap,
                                      const float up_cap) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) {
    return;
  }
  const int64_t gate_at = width == 0 ? 2 * idx : idx + (idx / width) * width;
  const int64_t up_at = width == 0 ? gate_at + 1 : gate_at + width;
  const float gate = load(gate_up[gate_at]);
  const float up = load(gate_up[up_at]);
  const float silu = tanhf(gate / gate_cap) * gate_cap / (1.0f + __expf(-gate));
  out[idx] = T(silu * tanhf(up / up_cap) * up_cap);
}

// dtype: 0 = f32, 1 = f16, 2 = bf16
extern "C" int launch_softcap_swiglu(const void *gate_up, void *out, int64_t n,
                                     int64_t width, float gate_cap,
                                     float up_cap, int dtype,
                                     cudaStream_t stream) {
  const unsigned int blocks =
      (unsigned int)((n + SOFTCAP_SWIGLU_THREADS - 1) / SOFTCAP_SWIGLU_THREADS);
  if (dtype == 0) {
    softcap_swiglu_kernel<<<blocks, SOFTCAP_SWIGLU_THREADS, 0, stream>>>(
        (const float *)gate_up, (float *)out, n, width, gate_cap, up_cap);
  } else if (dtype == 1) {
    softcap_swiglu_kernel<<<blocks, SOFTCAP_SWIGLU_THREADS, 0, stream>>>(
        (const __half *)gate_up, (__half *)out, n, width, gate_cap, up_cap);
  } else {
    softcap_swiglu_kernel<<<blocks, SOFTCAP_SWIGLU_THREADS, 0, stream>>>(
        (const __nv_bfloat16 *)gate_up, (__nv_bfloat16 *)out, n, width,
        gate_cap, up_cap);
  }
  return (int)cudaGetLastError();
}
