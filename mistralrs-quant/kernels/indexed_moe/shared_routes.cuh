#pragma once

// Routes on one expert are served by the first of them while its rows are still cached, so a batch streams
// each routed expert from memory once. Blocks are WARP_SIZE x warps and one thread votes per route.

static __device__ __forceinline__ bool
moe_route_shares_expert(const unsigned int *votes, int route) {
  return (votes[route / WARP_SIZE] >> (route % WARP_SIZE)) & 1u;
}

// False for a block whose expert is already served by an earlier route.
static __device__ __forceinline__ bool
moe_vote_shared_routes(const unsigned int *__restrict__ ids, int routes,
                       int own, unsigned int *votes) {
  const int tid = WARP_SIZE * threadIdx.y + threadIdx.x;
  const bool vote = tid < routes && ids[tid] == ids[own];
  const unsigned int ballot = __ballot_sync(0xffffffffu, vote);
  if (threadIdx.x == 0) {
    votes[threadIdx.y] = ballot;
  }
  __syncthreads();
  for (int route = 0; route < own; ++route) {
    if (moe_route_shares_expert(votes, route)) {
      return false;
    }
  }
  return true;
}
