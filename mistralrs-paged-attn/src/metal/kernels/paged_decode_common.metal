#pragma once

#include "utils.metal"
#include <metal_stdlib>

using namespace metal;

constant constexpr int PD_BLOCK = 32;
constant constexpr int PD_SIMDS = 4;
constant constexpr int PD_THREADS = PD_SIMDS * 32;
constant constexpr int PD_SHORT_SIMDS = 32;
constant constexpr int PD_SIMD_WIDTH = 32;

template <typename T> inline void pd_load8(const device T *p, thread float *out);

template <> inline void pd_load8<half>(const device half *p, thread float *out) {
  const half4 a = *(const device half4 *)p;
  const half4 b = *(const device half4 *)(p + 4);
  out[0] = a.x;
  out[1] = a.y;
  out[2] = a.z;
  out[3] = a.w;
  out[4] = b.x;
  out[5] = b.y;
  out[6] = b.z;
  out[7] = b.w;
}

template <>
inline void pd_load8<bfloat16_t>(const device bfloat16_t *p, thread float *out) {
  const uint4 w = *(const device uint4 *)p;
  out[0] = as_type<float>(w.x << 16);
  out[1] = as_type<float>(w.x & 0xFFFF0000u);
  out[2] = as_type<float>(w.y << 16);
  out[3] = as_type<float>(w.y & 0xFFFF0000u);
  out[4] = as_type<float>(w.z << 16);
  out[5] = as_type<float>(w.z & 0xFFFF0000u);
  out[6] = as_type<float>(w.w << 16);
  out[7] = as_type<float>(w.w & 0xFFFF0000u);
}
