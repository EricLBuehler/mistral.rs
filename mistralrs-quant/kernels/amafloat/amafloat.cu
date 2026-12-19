// AmaFloat lossless BF16 CUDA kernels (Huffman-coded high bytes + raw low
// bytes). Layout matches crates/amafloat-core/src/hgemv.rs (R=4, LB=8, NEXT=2,
// LOD=1).

#include <cuda_runtime.h>
#include <stdint.h>

typedef unsigned short bf16;

#define NT 256
#define WPB (NT / 32)
#define MINB 3
#define R 4
#define NEXT 2
#define LOD 1
#define LB 8
#define GS (32 / LB)
// x is staged in shared memory as f32 up to this many bytes (K <= 6144), as
// bf16 above: halves the footprint so large K still fits and keeps occupancy.
#define XS_F32_MAX_BYTES (24u * 1024u)

__device__ __forceinline__ float bf2f(bf16 x) {
  return __uint_as_float(((unsigned)x) << 16);
}

__device__ __forceinline__ bf16 f2bf(float f) {
  unsigned u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u)
    return (bf16)((u >> 16) | 0x40); // NaN
  u += 0x7fffu + ((u >> 16) & 1u);   // round to nearest even
  return (bf16)(u >> 16);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ void slice_of(int N, int S, int w, int &g0,
                                         int &g1) {
  long long G = N / R;
  g0 = (int)(w * G / S);
  g1 = (int)((w + 1) * G / S);
}

// Stage x into shared memory as f32 (HX = false) or bf16 (HX = true), 16-byte
// loads when x is 16-byte aligned (K is a multiple of 256).
template <bool HX>
__device__ __forceinline__ void stage_x(const bf16 *x, void *xs, int K) {
  if ((reinterpret_cast<uintptr_t>(x) & 15u) == 0) {
    const uint4 *xv = reinterpret_cast<const uint4 *>(x);
    for (int i = threadIdx.x; i < (K >> 3); i += NT) {
      const uint4 v = __ldg(xv + i);
      if (HX) {
        reinterpret_cast<uint4 *>(xs)[i] = v;
      } else {
        float4 *d = reinterpret_cast<float4 *>(xs) + 2 * i;
        d[0] = make_float4(
            __uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u),
            __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
        d[1] = make_float4(
            __uint_as_float(v.z << 16), __uint_as_float(v.z & 0xffff0000u),
            __uint_as_float(v.w << 16), __uint_as_float(v.w & 0xffff0000u));
      }
    }
  } else {
    for (int i = threadIdx.x; i < K; i += NT) {
      if (HX)
        reinterpret_cast<bf16 *>(xs)[i] = x[i];
      else
        reinterpret_cast<float *>(xs)[i] = bf2f(x[i]);
    }
  }
}

// The 8 x values of chunk c.
template <bool HX>
__device__ __forceinline__ void load_x8(const void *xs, int c, float (&xv)[8]) {
  if (HX) {
    const uint4 q = reinterpret_cast<const uint4 *>(xs)[c];
    const unsigned w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int i = 0; i < 4; i++) {
      xv[2 * i] = __uint_as_float(w[i] << 16);
      xv[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
  } else {
    const float4 xa = reinterpret_cast<const float4 *>(xs)[2 * c];
    const float4 xb = reinterpret_cast<const float4 *>(xs)[2 * c + 1];
    xv[0] = xa.x;
    xv[1] = xa.y;
    xv[2] = xa.z;
    xv[3] = xa.w;
    xv[4] = xb.x;
    xv[5] = xb.y;
    xv[6] = xb.z;
    xv[7] = xb.w;
  }
}

// Two bf16 (sym of LUT entry e0 : byte 2p of lw), (sym of e1 : byte 2p + 1 of
// lw) packed low half first.
__device__ __forceinline__ unsigned bf_pair(unsigned lw, unsigned e0,
                                            unsigned e1, int p) {
  const unsigned t =
      __byte_perm(e0, e1, 0x5010); // byte 1 = sym0, byte 3 = sym1
  return __byte_perm(lw, t, 0x7050 | ((2 * p + 1) << 8) | (2 * p));
}

__device__ __forceinline__ void store_rows(float (&acc)[R], bf16 *y,
                                           const bf16 *bias, int row0) {
#pragma unroll
  for (int r = 0; r < R; r++) {
    float a = warp_sum(acc[r]);
    if ((threadIdx.x & 31) == 0) {
      bf16 out_v = f2bf(a);
      if (bias != nullptr) {
        out_v = f2bf(bf2f(out_v) + bf2f(bias[row0 + r]));
      }
      y[row0 + r] = out_v;
    }
    acc[r] = 0.0f;
  }
}

template <bool HX>
__device__ __forceinline__ void hgemv_impl(
    const unsigned *__restrict__ stream, const unsigned *__restrict__ off,
    const unsigned char *__restrict__ lo,
    const unsigned short *__restrict__ lutg, const bf16 *__restrict__ x,
    const bf16 *__restrict__ bias, bf16 *__restrict__ y, int N, int K, int S) {
  extern __shared__ __align__(16) unsigned char xs_raw[];
  void *xs = xs_raw;
  __shared__ __align__(16) unsigned short lut[1 << LB];
  for (int i = threadIdx.x; i < (1 << LB) / 2; i += NT) {
    ((unsigned *)lut)[i] = __ldg((const unsigned *)lutg + i);
  }
  stage_x<HX>(x, xs, K);
  __syncthreads();

  const int w0 = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  for (int w = w0; w < S; w += gridDim.x * WPB) {
    int g0, g1;
    slice_of(N, S, w, g0, g1);
    const int nu = K >> 8, total = (g1 - g0) * nu;

    const unsigned *sb = stream + off[w] + lane;
    unsigned hi[R], lo_[R], nw0[R], nw1[R];
    int cnt[R], wi[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
      const unsigned *p = sb + r * 32;
      hi[r] = __ldg(p);
      lo_[r] = __ldg(p + 32 * R);
      nw0[r] = __ldg(p + 64 * R);
      nw1[r] = NEXT > 1 ? __ldg(p + 96 * R) : 0;
      cnt[r] = 64;
      wi[r] = NEXT + 2;
    }

    const unsigned char *pbase = lo + (size_t)g0 * R * K + lane * 8;
    int pu = 0;
    uint2 lb[LOD][R];
#pragma unroll
    for (int j = 0; j < LOD; j++) {
#pragma unroll
      for (int r = 0; r < R; r++) {
        if (j < total) {
          lb[j][r] = __ldg(reinterpret_cast<const uint2 *>(
              pbase + ((unsigned)r * K + (unsigned)pu * 256u)));
        }
      }
      if (++pu == nu) {
        pu = 0;
        pbase += (size_t)R * K;
      }
    }

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; r++)
      acc[r] = 0.0f;
    int u = 0, row0 = g0 * R;

    for (int it0 = 0; it0 < total; it0 += LOD) {
#pragma unroll
      for (int j = 0; j < LOD; j++) {
        const int it = it0 + j;
        if (it >= total)
          break;
        uint2 cl[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
          cl[r] = lb[j][r];
          if (it + LOD < total) {
            lb[j][r] = __ldg(reinterpret_cast<const uint2 *>(
                pbase + ((unsigned)r * K + (unsigned)pu * 256u)));
          }
        }
        if (++pu == nu) {
          pu = 0;
          pbase += (size_t)R * K;
        }
        float xv[8];
        load_x8<HX>(xs, lane + 32 * u, xv);
#pragma unroll
        for (int e = 0; e < 8; e += GS) {
#pragma unroll
          for (int r = 0; r < R; r++) {
            if (cnt[r] < GS * LB) {
              hi[r] |= nw0[r] >> cnt[r];
              lo_[r] |= __funnelshift_r(0u, nw0[r], cnt[r]);
              cnt[r] += 32;
              const unsigned nx =
                  __ldg(sb + ((unsigned)wi[r] * (32u * R) + r * 32u));
              if (NEXT > 1) {
                nw0[r] = nw1[r];
                nw1[r] = nx;
              } else {
                nw0[r] = nx;
              }
              wi[r]++;
            }
          }
          unsigned used[R];
#pragma unroll
          for (int r = 0; r < R; r++)
            used[r] = 0;
#pragma unroll
          for (int h = 0; h < GS; h++) {
            const int ee = e + h;
#pragma unroll
            for (int r = 0; r < R; r++) {
              const unsigned en = lut[hi[r] >> (32 - LB)];
              hi[r] = __funnelshift_l(lo_[r], hi[r], en);
              lo_[r] = __funnelshift_l(0u, lo_[r], en);
              used[r] += en;
              const unsigned lw = ee < 4 ? cl[r].x : cl[r].y;
              const float wv = __uint_as_float(
                  __byte_perm(lw, en, 0x5066 | ((ee & 3) << 8)));
              acc[r] = fmaf(wv, xv[ee], acc[r]);
            }
          }
#pragma unroll
          for (int r = 0; r < R; r++)
            cnt[r] -= used[r] & 0xff;
        }
        if (++u == nu) {
          u = 0;
          store_rows(acc, y, bias, row0);
          row0 += R;
        }
      }
    }
  }
}

#define HGEMV_ARGS                                                             \
  const unsigned *__restrict__ stream, const unsigned *__restrict__ off,       \
      const unsigned char *__restrict__ lo,                                    \
      const unsigned short *__restrict__ lutg, const bf16 *__restrict__ x,     \
      const bf16 *__restrict__ bias, bf16 *__restrict__ y, int N, int K, int S

__global__ void __launch_bounds__(NT, MINB) amafloat_hgemv(HGEMV_ARGS) {
  hgemv_impl<false>(stream, off, lo, lutg, x, bias, y, N, K, S);
}

__global__ void __launch_bounds__(NT, MINB) amafloat_hgemv_hx(HGEMV_ARGS) {
  hgemv_impl<true>(stream, off, lo, lutg, x, bias, y, N, K, S);
}

static inline bool use_half_xs(int k) {
  return (size_t)k * sizeof(float) > XS_F32_MAX_BYTES;
}
static inline size_t xs_bytes(int k) {
  return (size_t)k * (use_half_xs(k) ? sizeof(bf16) : sizeof(float));
}

__global__ void amafloat_dequant_bf16(const unsigned *__restrict__ stream,
                                      const unsigned *__restrict__ off,
                                      const unsigned char *__restrict__ lo,
                                      const unsigned short *__restrict__ lutg,
                                      bf16 *__restrict__ out, int N, int K,
                                      int S) {
  __shared__ __align__(16) unsigned short lut[1 << LB];
  for (int i = threadIdx.x; i < (1 << LB) / 2; i += NT) {
    ((unsigned *)lut)[i] = __ldg((const unsigned *)lutg + i);
  }
  __syncthreads();

  const int w0 = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  for (int w = w0; w < S; w += gridDim.x * WPB) {
    int g0, g1;
    slice_of(N, S, w, g0, g1);
    const int nu = K >> 8, total = (g1 - g0) * nu;

    const unsigned *sb = stream + off[w] + lane;
    unsigned hi[R], lo_[R], nw0[R], nw1[R];
    int cnt[R], wi[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
      const unsigned *p = sb + r * 32;
      hi[r] = __ldg(p);
      lo_[r] = __ldg(p + 32 * R);
      nw0[r] = __ldg(p + 64 * R);
      nw1[r] = NEXT > 1 ? __ldg(p + 96 * R) : 0;
      cnt[r] = 64;
      wi[r] = NEXT + 2;
    }

    // Low bytes one iteration ahead; cursor (pbase, pu) = next chunk to load.
    const unsigned char *pbase = lo + (size_t)g0 * R * K + lane * 8;
    int pu = 0;
    int u = 0, row0 = g0 * R;
    uint2 lb[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
      if (total > 0)
        lb[r] = __ldg(reinterpret_cast<const uint2 *>(pbase + (unsigned)r * K));
    }
    if (++pu == nu) {
      pu = 0;
      pbase += (size_t)R * K;
    }

    for (int it = 0; it < total; it++) {
      uint2 cl[R];
#pragma unroll
      for (int r = 0; r < R; r++) {
        cl[r] = lb[r];
        if (it + 1 < total) {
          lb[r] = __ldg(reinterpret_cast<const uint2 *>(
              pbase + ((unsigned)r * K + (unsigned)pu * 256u)));
        }
      }
      if (++pu == nu) {
        pu = 0;
        pbase += (size_t)R * K;
      }

      unsigned packed[R][4];
#pragma unroll
      for (int e = 0; e < 8; e += GS) {
#pragma unroll
        for (int r = 0; r < R; r++) {
          if (cnt[r] < GS * LB) {
            hi[r] |= nw0[r] >> cnt[r];
            lo_[r] |= __funnelshift_r(0u, nw0[r], cnt[r]);
            cnt[r] += 32;
            const unsigned nx =
                __ldg(sb + ((unsigned)wi[r] * (32u * R) + r * 32u));
            if (NEXT > 1) {
              nw0[r] = nw1[r];
              nw1[r] = nx;
            } else {
              nw0[r] = nx;
            }
            wi[r]++;
          }
        }
        unsigned used[R];
#pragma unroll
        for (int r = 0; r < R; r++)
          used[r] = 0;

        unsigned en[R][GS];
#pragma unroll
        for (int h = 0; h < GS; h++) {
#pragma unroll
          for (int r = 0; r < R; r++) {
            en[r][h] = lut[hi[r] >> (32 - LB)];
            hi[r] = __funnelshift_l(lo_[r], hi[r], en[r][h]);
            lo_[r] = __funnelshift_l(0u, lo_[r], en[r][h]);
            used[r] += en[r][h];
          }
        }
#pragma unroll
        for (int r = 0; r < R; r++) {
          cnt[r] -= used[r] & 0xff;
          const unsigned lw = e < 4 ? cl[r].x : cl[r].y;
          packed[r][(e >> 1) + 0] = bf_pair(lw, en[r][0], en[r][1], 0);
          packed[r][(e >> 1) + 1] = bf_pair(lw, en[r][2], en[r][3], 1);
        }
      }

      const size_t col = (size_t)(lane + 32 * u) * 8;
#pragma unroll
      for (int r = 0; r < R; r++) {
        *reinterpret_cast<uint4 *>(out + (size_t)(row0 + r) * K + col) =
            make_uint4(packed[r][0], packed[r][1], packed[r][2], packed[r][3]);
      }
      if (++u == nu) {
        u = 0;
        row0 += R;
      }
    }
  }
}

__global__ void amafloat_gather_rows(const unsigned *__restrict__ stream,
                                     const unsigned *__restrict__ off,
                                     const unsigned char *__restrict__ lo,
                                     const unsigned short *__restrict__ lutg,
                                     const unsigned *__restrict__ ids,
                                     bf16 *__restrict__ out, int num_ids, int N,
                                     int K, int S, float scale,
                                     bool has_scale) {
  __shared__ __align__(16) unsigned short lut[1 << LB];
  for (int i = threadIdx.x; i < (1 << LB) / 2; i += NT) {
    ((unsigned *)lut)[i] = __ldg((const unsigned *)lutg + i);
  }
  __syncthreads();

  const int warp = blockIdx.x * WPB + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (warp >= num_ids)
    return;

  const int t = (int)ids[warp];
  if (t < 0 || t >= N)
    return;

  const long long G = N / R;
  const int g = t / R;
  const int r = t % R;
  const int s = (int)(((long long)(g + 1) * S - 1) / G);
  const int g0 = (int)((long long)s * G / S);
  const int nu = K >> 8;

  const unsigned *sb = stream + off[s] + r * 32 + lane;
  unsigned hi = __ldg(sb);
  unsigned lo_ = __ldg(sb + 32 * R);
  unsigned nw0 = __ldg(sb + 64 * R);
  unsigned nw1 = NEXT > 1 ? __ldg(sb + 96 * R) : 0;
  int cnt = 64;
  int wi = NEXT + 2;

  const int skip_iters = (g - g0) * nu;
  for (int it = 0; it < skip_iters; it++) {
#pragma unroll
    for (int e = 0; e < 8; e += GS) {
      if (cnt < GS * LB) {
        hi |= nw0 >> cnt;
        lo_ |= __funnelshift_r(0u, nw0, cnt);
        cnt += 32;
        const unsigned nx = __ldg(sb + ((unsigned)wi * (32u * R)));
        if (NEXT > 1) {
          nw0 = nw1;
          nw1 = nx;
        } else {
          nw0 = nx;
        }
        wi++;
      }
      unsigned used = 0;
#pragma unroll
      for (int h = 0; h < GS; h++) {
        const unsigned en = lut[hi >> (32 - LB)];
        hi = __funnelshift_l(lo_, hi, en);
        lo_ = __funnelshift_l(0u, lo_, en);
        used += en;
      }
      cnt -= used & 0xff;
    }
  }

  const unsigned char *row_lo = lo + (size_t)t * K + lane * 8;
  bf16 *row_out = out + (size_t)warp * K;
  for (int u = 0; u < nu; u++) {
    const uint2 cl =
        __ldg(reinterpret_cast<const uint2 *>(row_lo + (size_t)u * 256u));
    unsigned packed[4];
#pragma unroll
    for (int e = 0; e < 8; e += GS) {
      if (cnt < GS * LB) {
        hi |= nw0 >> cnt;
        lo_ |= __funnelshift_r(0u, nw0, cnt);
        cnt += 32;
        const unsigned nx = __ldg(sb + ((unsigned)wi * (32u * R)));
        if (NEXT > 1) {
          nw0 = nw1;
          nw1 = nx;
        } else {
          nw0 = nx;
        }
        wi++;
      }
      unsigned used = 0, en[GS];
#pragma unroll
      for (int h = 0; h < GS; h++) {
        en[h] = lut[hi >> (32 - LB)];
        hi = __funnelshift_l(lo_, hi, en[h]);
        lo_ = __funnelshift_l(0u, lo_, en[h]);
        used += en[h];
      }
      cnt -= used & 0xff;
      const unsigned lw = e < 4 ? cl.x : cl.y;
      packed[(e >> 1) + 0] = bf_pair(lw, en[0], en[1], 0);
      packed[(e >> 1) + 1] = bf_pair(lw, en[2], en[3], 1);
    }
    if (has_scale) {
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const unsigned a = f2bf(bf2f((bf16)(packed[i] & 0xffffu)) * scale);
        const unsigned b = f2bf(bf2f((bf16)(packed[i] >> 16)) * scale);
        packed[i] = a | (b << 16);
      }
    }
    *reinterpret_cast<uint4 *>(row_out + (size_t)(lane + 32 * u) * 8) =
        make_uint4(packed[0], packed[1], packed[2], packed[3]);
  }
}

extern "C" int amafloat_prepare_hgemv(int k, int *out_grid, int *out_max_smem) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return -1;
  }

  int max_smem = 0;
  int sms = 0;
  if (cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                             dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return -1;
  }
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) !=
      cudaSuccess) {
    (void)cudaGetLastError();
    return -1;
  }
  if (out_max_smem != nullptr)
    *out_max_smem = max_smem;

  const void *fn = use_half_xs(k) ? (const void *)amafloat_hgemv_hx
                                  : (const void *)amafloat_hgemv;
  cudaFuncAttributes attr;
  if (cudaFuncGetAttributes(&attr, fn) != cudaSuccess) {
    (void)cudaGetLastError();
    return -1;
  }

  const size_t smem_bytes = xs_bytes(k);
  const size_t static_smem = attr.sharedSizeBytes;
  if (smem_bytes + static_smem > (size_t)max_smem) {
    return -1;
  }
  // Only raise the kernel attribute monotonically so smaller layers cannot
  // shrink maxDynamicSharedMemorySize below what an earlier larger layer needs,
  // and compare against attr.maxDynamicSharedSizeBytes so exact 48 KiB
  // dynamic + static LUT still opts in.
  if (smem_bytes > (size_t)attr.maxDynamicSharedSizeBytes) {
    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)smem_bytes) != cudaSuccess) {
      (void)cudaGetLastError();
      return -1;
    }
  }

  int occ = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, NT, smem_bytes) !=
      cudaSuccess) {
    (void)cudaGetLastError();
    occ = 1;
  }
  if (occ < 1)
    occ = 1;
  if (out_grid != nullptr)
    *out_grid = sms * occ;
  return 0;
}

extern "C" int
launch_amafloat_hgemv(const unsigned *stream_words, const unsigned *off,
                      const unsigned char *lo, const unsigned short *lut,
                      const unsigned short *x, const unsigned short *bias,
                      unsigned short *y, int n, int k, int slices, int grid,
                      cudaStream_t cuda_stream) {
  const size_t smem_bytes = xs_bytes(k);
  if (use_half_xs(k)) {
    amafloat_hgemv_hx<<<grid, NT, smem_bytes, cuda_stream>>>(
        stream_words, off, lo, lut, x, bias, y, n, k, slices);
  } else {
    amafloat_hgemv<<<grid, NT, smem_bytes, cuda_stream>>>(
        stream_words, off, lo, lut, x, bias, y, n, k, slices);
  }
  return static_cast<int>(cudaGetLastError());
}

extern "C" int
launch_amafloat_dequant_bf16(const unsigned *stream_words, const unsigned *off,
                             const unsigned char *lo, const unsigned short *lut,
                             unsigned short *out, int n, int k, int slices,
                             cudaStream_t cuda_stream) {
  int blocks = (slices + WPB - 1) / WPB;
  if (blocks < 1)
    blocks = 1;
  if (blocks > 4096)
    blocks = 4096;
  amafloat_dequant_bf16<<<blocks, NT, 0, cuda_stream>>>(stream_words, off, lo,
                                                        lut, out, n, k, slices);
  return static_cast<int>(cudaGetLastError());
}

extern "C" int
launch_amafloat_gather_rows(const unsigned *stream_words, const unsigned *off,
                            const unsigned char *lo, const unsigned short *lut,
                            const unsigned *ids, unsigned short *out,
                            int num_ids, int n, int k, int slices, float scale,
                            bool has_scale, cudaStream_t cuda_stream) {
  if (num_ids <= 0)
    return 0;
  int blocks = (num_ids + WPB - 1) / WPB;
  amafloat_gather_rows<<<blocks, NT, 0, cuda_stream>>>(
      stream_words, off, lo, lut, ids, out, num_ids, n, k, slices, scale,
      has_scale);
  return static_cast<int>(cudaGetLastError());
}
