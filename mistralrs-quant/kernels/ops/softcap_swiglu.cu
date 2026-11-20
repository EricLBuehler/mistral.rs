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

// Input alternates gate, up; out = softcap(gate) * sigmoid(gate) * softcap(up).
template <typename T>
__global__ void softcap_swiglu_kernel(const T *__restrict__ gate_up,
                                      T *__restrict__ out, const int64_t n,
                                      const float gate_cap,
                                      const float up_cap) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) {
    return;
  }
  const float gate = load(gate_up[2 * idx]);
  const float up = load(gate_up[2 * idx + 1]);
  const float silu = tanhf(gate / gate_cap) * gate_cap / (1.0f + __expf(-gate));
  out[idx] = T(silu * tanhf(up / up_cap) * up_cap);
}

// dtype: 0 = f32, 1 = f16, 2 = bf16
extern "C" int launch_softcap_swiglu(const void *gate_up, void *out, int64_t n,
                                     float gate_cap, float up_cap, int dtype,
                                     cudaStream_t stream) {
  const unsigned int blocks =
      (unsigned int)((n + SOFTCAP_SWIGLU_THREADS - 1) / SOFTCAP_SWIGLU_THREADS);
  if (dtype == 0) {
    softcap_swiglu_kernel<<<blocks, SOFTCAP_SWIGLU_THREADS, 0, stream>>>(
        (const float *)gate_up, (float *)out, n, gate_cap, up_cap);
  } else if (dtype == 1) {
    softcap_swiglu_kernel<<<blocks, SOFTCAP_SWIGLU_THREADS, 0, stream>>>(
        (const __half *)gate_up, (__half *)out, n, gate_cap, up_cap);
  } else {
    softcap_swiglu_kernel<<<blocks, SOFTCAP_SWIGLU_THREADS, 0, stream>>>(
        (const __nv_bfloat16 *)gate_up, (__nv_bfloat16 *)out, n, gate_cap,
        up_cap);
  }
  return (int)cudaGetLastError();
}
