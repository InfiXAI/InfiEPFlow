#pragma once

#include <algorithm>
#include <climits>
#include <cooperative_groups.h>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include "metadata_window.cuh"

namespace infiepflow::planner {

// One compute count and one distinct remote token count per destination rank.
__host__ __device__ constexpr int assignment_metric_fields(PlannerGeometry geometry) {
  return 2 * geometry.ranks;
}

struct AssignmentLaunchConfig {
  const void* kernel;
  int blocks_per_candidate;
  size_t shared_bytes;
};

struct AssignmentBuffers {
  const int64_t* logical;
  const int* order;
  const int* quota;
  const int* expert_to_slot;
  const int* slot_to_expert;
  const int* status;
  const int* prefixes;
  const int* targets;
  uint8_t* destination_ranks;
  int* metric_partial;
  int64_t* physical;
  int* reverse;
  int* selected;
  int* endpoints;
};

template <int Width>
__device__ __forceinline__ unsigned subgroup_mask(int thread) {
  if constexpr (Width == 32) return 0xffffffffu;
  else return ((1u << Width) - 1) << (thread % 32 / Width * Width);
}

__device__ __forceinline__ int destination(const int* prefix, const int* target, int order, int ranks) {
  int j = 0;
  while (j < ranks - 1 && order >= prefix[j]) ++j;
  return target[j];
}

// The rank's first CTA consumes all local partials and all peer rows.
__device__ void choose_from_windows(const AssignmentBuffers& buffers, WindowView window,
                                    int workers, int cap, PlannerGeometry geometry, int* scores) {
  const int thread = threadIdx.x, lane = thread % 32, warp = thread / 32;
  const int ranks = geometry.ranks, candidates = geometry.candidates();
  int* local = window.local_row();
  const int fields = assignment_metric_fields(geometry);
  for (int i = thread; i < candidates * fields; i += T) {
    const int field = i & (fields - 1);
    const int* partial = buffers.metric_partial + (i - field) * workers + field;
    int total = 0;
    #pragma unroll 8
    for (int block = 0; block < workers; ++block) total += partial[block * fields];
    local[i] = total;
  }

  const ncclCoopCta coop{};
  ncclLsaBarrierSession<ncclCoopCta> lsa(coop, window.comm, ncclTeamTagLsa(), 0);
  lsa.sync(coop, cuda::memory_order_acq_rel);

  const int target = lane & (ranks - 1);
  const unsigned subgroup = ((1u << ranks) - 1) << (lane - target);
  const int rank_bits = __ffs(ranks) - 1;
  const int sources_per_warp = 32 >> rank_bits;
  for (int candidate = warp; candidate < candidates; candidate += T / 32) {
    // One subgroup reads the destinations for a source. Row sums give sends,
    // and reducing across subgroups gives per-destination load and receives.
    int load = 0, received = 0, peak = 0;
    int* endpoints = buffers.endpoints + candidate * geometry.endpoint_fields();
    for (int source = lane >> rank_bits; source < ranks; source += sources_per_warp) {
      const int* row = window.row(source) + candidate * fields;
      load += row[target];
      const int tokens = row[ranks + target];
      received += tokens;
      const int sent = __reduce_add_sync(subgroup, tokens);
      if (target == 0) {
        endpoints[geometry.local_send_offset() + source] = sent;
        peak = max(peak, sent);
      }
    }
    for (int offset = 16; offset >= ranks; offset /= 2) {
      load += __shfl_down_sync(0xffffffffu, load, offset);
      received += __shfl_down_sync(0xffffffffu, received, offset);
    }
    bool valid = buffers.status[candidate] == 1;
    if (lane < ranks) {
      endpoints[target] = load;
      endpoints[ranks + target] = 0;
      endpoints[2 * ranks + target] = 0;
      endpoints[geometry.local_receive_offset() + target] = received;
      valid &= load <= cap;
      peak = max(peak, received);
    }
    valid = __all_sync(0xffffffffu, valid);
    peak = __reduce_max_sync(0xffffffffu, peak);
    if (lane == 0) scores[candidate] = valid ? peak : INT_MAX;
  }
  // Retire these reads before the next planner phase reuses the registered window.
  lsa.sync(coop, cuda::memory_order_acq_rel);
  if (thread == 0) {
    int best = INT_MAX, winner = -1;
    for (int candidate = 0; candidate < candidates; ++candidate) {
      if (scores[candidate] < best) {
        best = scores[candidate];
        winner = candidate;
      }
    }
    *buffers.selected = winner;
  }
}

// Budget registers for five 256-thread CTAs per SM.
template <int Group>
__global__ __launch_bounds__(T, 5) void assign_and_select(
    const AssignmentBuffers buffers, int tokens, int topk, int source, int cap,
    PlannerGeometry geometry, WindowView window) {
  const int thread = threadIdx.x, candidate = blockIdx.y;
  const int ranks = geometry.ranks, experts = geometry.experts, candidates = geometry.candidates();
  const int fields = assignment_metric_fields(geometry);
  const bool valid = buffers.status[candidate] != 0;
  auto grid = cooperative_groups::this_grid();

  constexpr bool cache = Group > 1;
  const int stride = ranks + cache;
  extern __shared__ int scratch[];
  int* counts = scratch;
  const int* prefixes = buffers.prefixes + candidate * experts * ranks;
  const int* targets = buffers.targets + candidate * experts * ranks;
  if constexpr (cache) {
    int* cached_prefixes = scratch + fields;
    int* cached_targets = cached_prefixes + experts * stride;
    const int rank_bits = __ffs(ranks) - 1;
    if (valid) for (int i = thread; i < experts * ranks; i += T) {
      const int padded = i + (i >> rank_bits);
      cached_prefixes[padded] = prefixes[i];
      cached_targets[padded] = targets[i];
    }
    prefixes = cached_prefixes;
    targets = cached_targets;
  }
  if (thread < fields) counts[thread] = 0;
  __syncthreads();

  const int lane = thread % Group, edges = tokens * topk;
  const unsigned mask = subgroup_mask<Group>(thread);
  uint8_t* destinations = buffers.destination_ranks + candidate * edges;
  const int token_blocks = (tokens + T - 1) / T;
  if (valid) for (int tile = blockIdx.x; tile < token_blocks; tile += gridDim.x) {
    for (int local_token = thread / Group; local_token < T; local_token += T / Group) {
      const int token = tile * T + local_token;
      if (token >= tokens) break;
      const int begin = token * topk;
      unsigned rank_mask = 0;
      if constexpr (Group == 1) {
        for (int k = 0; k < topk; ++k) {
          const int i = begin + k, offset = int(buffers.logical[i]) * stride;
          const int rank = destination(prefixes + offset, targets + offset, buffers.order[i], ranks);
          destinations[i] = rank;
          rank_mask |= 1u << rank;
          atomicAdd(counts + rank, 1);
        }
      } else {
        int rank = ranks;
        if (lane < topk) {
          const int i = begin + lane, offset = int(buffers.logical[i]) * stride;
          rank = destination(prefixes + offset, targets + offset, buffers.order[i], ranks);
          destinations[i] = rank;
        }
        rank_mask = __reduce_or_sync(mask, lane < topk ? 1u << rank : 0u);
        const unsigned equal = __match_any_sync(mask, rank);
        if (lane < topk && thread % 32 == __ffs(equal) - 1) atomicAdd(counts + rank, __popc(equal));
      }
      for (int rank = lane; rank < ranks; rank += Group) {
        if (rank != source && (rank_mask & (1u << rank))) atomicAdd(counts + ranks + rank, 1);
      }
    }
  }
  __syncthreads();
  if (thread < fields)
    buffers.metric_partial[(candidate * gridDim.x + blockIdx.x) * fields + thread] = counts[thread];
  grid.sync();

  if (blockIdx.x == 0 && candidate == 0)
    choose_from_windows(buffers, window, gridDim.x, cap, geometry, scratch);
  grid.sync();

  const int winner = *buffers.selected;
  const int block = candidate * gridDim.x + blockIdx.x;
  const int grid_threads = gridDim.x * candidates * T;
  const int masters = geometry.masters_per_rank(), slots_per_rank = geometry.slots_per_rank();
  for (int i = block * T + thread; i < max(edges, 2 * experts); i += grid_threads) {
    if (i < edges) {
      int64_t slot = -1;
      if (winner >= 0) {
        const int rank = buffers.destination_ranks[winner * edges + i];
        slot = buffers.expert_to_slot[(winner * ranks + rank) * experts + buffers.logical[i]];
      }
      buffers.physical[i] = slot;
    }
    if (i < 2 * experts) {
      int expert = winner < 0 ? -1 : buffers.slot_to_expert[winner * 2 * experts + i];
      const int slot_rank = i / slots_per_rank;
      if (expert >= 0 && i - slot_rank * slots_per_rank >= masters) {
        int assigned_edges = 0;
        for (int s = 0; s < ranks; ++s)
          assigned_edges += buffers.quota[((winner * ranks + s) * ranks + slot_rank) * experts + expert];
        if (assigned_edges == 0) expert = -1;
      }
      buffers.reverse[i] = expert;
    }
  }
}

inline cudaError_t configure_assignment(int tokens, int topk, int device, PlannerGeometry geometry,
                                        AssignmentLaunchConfig* launch) {
  static_assert((2 * kMaxExperts * (kMaxRanks + 1) + 2 * kMaxRanks) * sizeof(int) <= 47 * 1024);
  const bool cache = geometry.experts >= 128 && topk > 2;
  const void* kernel;
  if (!cache) kernel = reinterpret_cast<const void*>(assign_and_select<1>);
  else if (topk <= 4) kernel = reinterpret_cast<const void*>(assign_and_select<4>);
  else if (topk <= 8) kernel = reinterpret_cast<const void*>(assign_and_select<8>);
  else if (topk <= 16) kernel = reinterpret_cast<const void*>(assign_and_select<16>);
  else kernel = reinterpret_cast<const void*>(assign_and_select<32>);

  const int fields = assignment_metric_fields(geometry);
  const int cached_ints = cache ? 2 * geometry.experts * (geometry.ranks + 1) : 0;
  // The first CTA uses the same scratch for the candidate scores after assignment.
  const size_t shared_bytes = sizeof(int) * std::max(fields + cached_ints, geometry.candidates());
  int sm_count = 0, blocks_per_sm = 0;
  auto error = cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device);
  if (error != cudaSuccess) return error;
  error = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, T, shared_bytes);
  if (error != cudaSuccess) return error;
  const int workers = sm_count * blocks_per_sm / geometry.candidates();
  if (workers == 0) return cudaErrorCooperativeLaunchTooLarge;
  *launch = {kernel, std::min((tokens + T - 1) / T, workers), shared_bytes};
  return cudaSuccess;
}

inline cudaError_t launch_assignment_and_select(const AssignmentLaunchConfig& launch, AssignmentBuffers buffers,
    int tokens, int topk, int source, int cap, PlannerGeometry geometry, WindowView window,
    cudaStream_t stream) {
  void* args[] = {&buffers, &tokens, &topk, &source, &cap, &geometry, &window};
  return cudaLaunchCooperativeKernel(launch.kernel, dim3(launch.blocks_per_candidate, geometry.candidates()),
      T, args, launch.shared_bytes, stream);
}

}  // namespace infiepflow::planner
