#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace mistralrs_dynamic_lora {

constexpr int kWarpSize = 32;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / kWarpSize;

struct alignas(8) SlotDescriptor {
  uint64_t a;
  uint64_t b;
  uint32_t rank;
  float scale;
};

static_assert(sizeof(SlotDescriptor) == 24);
static_assert(offsetof(SlotDescriptor, rank) == 16);
static_assert(offsetof(SlotDescriptor, scale) == 20);

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
    value += __shfl_down_sync(0xffffffff, value, offset);
  }
  return value;
}

template <typename T> struct PairOps;

template <> struct PairOps<__half> {
  using Pair = half2;

  __device__ __forceinline__ static float dot(Pair lhs, Pair rhs) {
    const float2 lhs_f = __half22float2(lhs);
    const float2 rhs_f = __half22float2(rhs);
    return lhs_f.x * rhs_f.x + lhs_f.y * rhs_f.y;
  }

  __device__ __forceinline__ static float to_float(__half value) {
    return __half2float(value);
  }

  __device__ __forceinline__ static __half from_float(float value) {
    return __float2half_rn(value);
  }
};

template <> struct PairOps<__nv_bfloat16> {
  using Pair = __nv_bfloat162;

  __device__ __forceinline__ static float dot(Pair lhs, Pair rhs) {
    return __bfloat162float(lhs.x) * __bfloat162float(rhs.x) +
           __bfloat162float(lhs.y) * __bfloat162float(rhs.y);
  }

  __device__ __forceinline__ static float to_float(__nv_bfloat16 value) {
    return __bfloat162float(value);
  }

  __device__ __forceinline__ static __nv_bfloat16 from_float(float value) {
    return __float2bfloat16(value);
  }
};

template <> struct PairOps<float> {
  using Pair = float2;

  __device__ __forceinline__ static float dot(Pair lhs, Pair rhs) {
    return lhs.x * rhs.x + lhs.y * rhs.y;
  }

  __device__ __forceinline__ static float to_float(float value) {
    return value;
  }

  __device__ __forceinline__ static float from_float(float value) {
    return value;
  }
};

// Adapter of `row`, or false when the row runs the base model at this site.
__device__ __forceinline__ bool row_descriptor(const SlotDescriptor *table,
                                               const uint32_t *row_slots,
                                               int row, int num_slots,
                                               SlotDescriptor *descriptor) {
  const uint32_t slot = row_slots[row];
  if (slot >= static_cast<uint32_t>(num_slots)) {
    return false;
  }
  *descriptor = table[slot];
  return descriptor->rank != 0;
}

// Block-wide dot product valid on thread 0; every kernel shares this summation order.
template <typename T>
__device__ __forceinline__ float
block_dot(const typename PairOps<T>::Pair *__restrict__ lhs,
          const typename PairOps<T>::Pair *__restrict__ rhs, int pair_count,
          float *warp_sums) {
  const int lane = threadIdx.x % kWarpSize;
  const int warp = threadIdx.x / kWarpSize;
  float sum = 0.0f;
  for (int pair = threadIdx.x; pair < pair_count; pair += kThreads) {
    sum += PairOps<T>::dot(__ldg(lhs + pair), __ldg(rhs + pair));
  }
  sum = warp_sum(sum);
  if (lane == 0) {
    warp_sums[warp] = sum;
  }
  __syncthreads();
  if (warp == 0) {
    sum = lane < kWarps ? warp_sums[lane] : 0.0f;
    sum = warp_sum(sum);
  }
  return sum;
}

// Writes hidden values [first_rank, last_rank) of the row, rounded to T, through thread 0.
template <typename T>
__device__ __forceinline__ void
shrink_row(const T *__restrict__ row_input, const SlotDescriptor &descriptor,
           T *__restrict__ row_hidden, int input_features, int first_rank,
           int last_rank, float *warp_sums) {
  using Pair = typename PairOps<T>::Pair;
  const Pair *input_pairs = reinterpret_cast<const Pair *>(row_input);
  const T *a = reinterpret_cast<const T *>(descriptor.a);
  const int pair_count = input_features / 2;
  for (int rank_row = first_rank; rank_row < last_rank; ++rank_row) {
    const Pair *a_pairs = reinterpret_cast<const Pair *>(
        a + static_cast<size_t>(rank_row) * input_features);
    const float sum = block_dot<T>(a_pairs, input_pairs, pair_count, warp_sums);
    if (threadIdx.x == 0) {
      row_hidden[rank_row] = PairOps<T>::from_float(sum);
    }
    __syncthreads();
  }
}

// One warp adds one output column's delta: round, then scale, then add.
template <typename T>
__device__ __forceinline__ void
expand_column(const SlotDescriptor &descriptor, const T *__restrict__ row_hidden,
              T *__restrict__ row_output, int output_col) {
  const int lane = threadIdx.x % kWarpSize;
  const int rank = static_cast<int>(descriptor.rank);
  const T *b = reinterpret_cast<const T *>(descriptor.b);
  float sum = 0.0f;
  for (int rank_col = lane; rank_col < rank; rank_col += kWarpSize) {
    const size_t b_index = static_cast<size_t>(output_col) * rank + rank_col;
    sum += PairOps<T>::to_float(b[b_index]) *
           PairOps<T>::to_float(row_hidden[rank_col]);
  }
  sum = warp_sum(sum);
  if (lane == 0) {
    const float base = PairOps<T>::to_float(row_output[output_col]);
    T delta = PairOps<T>::from_float(sum);
    if (descriptor.scale != 1.0f) {
      delta =
          PairOps<T>::from_float(PairOps<T>::to_float(delta) * descriptor.scale);
    }
    row_output[output_col] =
        PairOps<T>::from_float(base + PairOps<T>::to_float(delta));
  }
}

// A row's blocks split the table's rank range; those past the row's own rank exit on its descriptor.
template <typename T>
__global__ void shrink(const T *__restrict__ input,
                       const SlotDescriptor *__restrict__ table,
                       const uint32_t *__restrict__ row_slots,
                       T *__restrict__ hidden, int input_features,
                       int hidden_stride, int num_slots, int rank_blocks) {
  const int row = static_cast<int>(blockIdx.x) / rank_blocks;
  const int rank_block = static_cast<int>(blockIdx.x) - row * rank_blocks;
  SlotDescriptor descriptor;
  if (!row_descriptor(table, row_slots, row, num_slots, &descriptor)) {
    return;
  }
  const int block_ranks = 1 + (hidden_stride - 1) / rank_blocks;
  const int first_rank = rank_block * block_ranks;
  const int last_rank =
      min(first_rank + block_ranks, static_cast<int>(descriptor.rank));
  if (first_rank >= last_rank) {
    return;
  }
  __shared__ float warp_sums[kWarps];
  shrink_row<T>(input + static_cast<size_t>(row) * input_features, descriptor,
                hidden + static_cast<size_t>(row) * hidden_stride,
                input_features, first_rank, last_rank, warp_sums);
}

template <typename T>
__global__ void expand_add(const SlotDescriptor *__restrict__ table,
                           const uint32_t *__restrict__ row_slots,
                           const T *__restrict__ hidden, T *__restrict__ output,
                           int output_features, int hidden_stride,
                           int num_slots, int output_blocks) {
  const int row = static_cast<int>(blockIdx.x) / output_blocks;
  const int output_block = static_cast<int>(blockIdx.x) - row * output_blocks;
  const int output_col = output_block * kWarps + threadIdx.x / kWarpSize;
  if (output_col >= output_features) {
    return;
  }
  SlotDescriptor descriptor;
  if (!row_descriptor(table, row_slots, row, num_slots, &descriptor)) {
    return;
  }
  expand_column<T>(descriptor, hidden + static_cast<size_t>(row) * hidden_stride,
                   output + static_cast<size_t>(row) * output_features,
                   output_col);
}

struct Launch {
  const void *input;
  const SlotDescriptor *table;
  const uint32_t *row_slots;
  void *hidden;
  void *output;
  int rows;
  int num_slots;
  int input_features;
  int output_features;
  int max_rank;
  int rank_blocks;
};

template <typename T> int launch(const Launch &args, cudaStream_t stream) {
  if (args.rows <= 0 || args.num_slots <= 0 || args.input_features <= 0 ||
      args.output_features <= 0 || args.max_rank <= 0 ||
      args.rank_blocks <= 0 || args.rank_blocks > args.max_rank) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const T *input = static_cast<const T *>(args.input);
  T *output = static_cast<T *>(args.output);

  T *hidden = static_cast<T *>(args.hidden);
  const unsigned int shrink_blocks =
      static_cast<unsigned int>(args.rows * args.rank_blocks);
  shrink<T><<<shrink_blocks, kThreads, 0, stream>>>(
      input, args.table, args.row_slots, hidden, args.input_features,
      args.max_rank, args.num_slots, args.rank_blocks);
  cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess) {
    return static_cast<int>(status);
  }

  const int output_blocks = 1 + (args.output_features - 1) / kWarps;
  const unsigned int expand_blocks =
      static_cast<unsigned int>(args.rows * output_blocks);
  expand_add<T><<<expand_blocks, kThreads, 0, stream>>>(
      args.table, args.row_slots, hidden, output, args.output_features,
      args.max_rank, args.num_slots, output_blocks);
  return static_cast<int>(cudaGetLastError());
}

} // namespace mistralrs_dynamic_lora

extern "C" int
launch_dynamic_lora_f16(const mistralrs_dynamic_lora::Launch *args,
                        cudaStream_t stream) {
  return mistralrs_dynamic_lora::launch<__half>(*args, stream);
}

extern "C" int
launch_dynamic_lora_bf16(const mistralrs_dynamic_lora::Launch *args,
                         cudaStream_t stream) {
  return mistralrs_dynamic_lora::launch<__nv_bfloat16>(*args, stream);
}

extern "C" int
launch_dynamic_lora_f32(const mistralrs_dynamic_lora::Launch *args,
                        cudaStream_t stream) {
  return mistralrs_dynamic_lora::launch<float>(*args, stream);
}
