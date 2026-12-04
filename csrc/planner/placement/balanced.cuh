#pragma once

#include "../placement_config.cuh"

namespace infiepflow::planner {

__device__ __forceinline__ void initialize_master_masks(unsigned* expert_rank_masks, PlannerGeometry geometry) {
  const int expert = threadIdx.x;
  if (expert < geometry.experts) expert_rank_masks[expert] = 1u << (expert / geometry.masters_per_rank());
  __syncthreads();
}

__device__ __forceinline__ void balance_master_quotas(
    int* quota, unsigned* expert_rank_masks, int* rank_expert_loads, int* rank_loads,
    int* source_order, PlannerGeometry geometry) {
  const int thread = threadIdx.x;
  const int ranks = geometry.ranks, experts = geometry.experts, masters = geometry.masters_per_rank();
  __shared__ int donor_rank, receiver_rank, remaining_deficit, receiver_deficit, transfer_expert, transfer_count;
  // Compute feasibility fallback: each receiver imports only one original
  // master group. Filling the whole deficit takes at most R-1 actions.
  int total = 0;
  if (thread == 0)
    for (int r = 0; r < ranks; ++r) total += rank_loads[r];
  for (int step = 0; step < ranks - 1; ++step) {
    bool balanced = false;
    if (thread == 0) {
      int donor = 0, receiver = 0, surplus = -1, deficit = -1;
      for (int r = 0; r < ranks; ++r) {
        const int delta = rank_loads[r] - (total / ranks + (r < total % ranks));
        if (delta > surplus) donor = r, surplus = delta;
        if (-delta > deficit) receiver = r, deficit = -delta;
      }
      balanced = surplus <= 0;
      donor_rank = donor; receiver_rank = receiver;
      receiver_deficit = remaining_deficit = deficit;
    }
    if (__syncthreads_or(balanced)) break;
    if (thread < ranks) {
      // Visit self first, then every other source in ascending rank order.
      const int position = thread == receiver_rank ? 0 : 1 + thread - (thread > receiver_rank);
      source_order[position] = thread;
    }
    __syncthreads();
    while (remaining_deficit > 0) {
      if (thread == 0) {
        int expert = donor_rank * masters;
        for (int e = expert + 1; e < (donor_rank + 1) * masters; ++e)
          if (rank_expert_loads[donor_rank * experts + e] > rank_expert_loads[donor_rank * experts + expert]) expert = e;
        transfer_expert = expert;
        transfer_count = min(remaining_deficit, rank_expert_loads[donor_rank * experts + expert]);
      }
      __syncthreads();
      if (transfer_count <= 0) break;
      // Consume source quotas in priority order with a warp prefix.
      if (thread < ranks) {
        int* row = quota + source_order[thread] * ranks * experts + transfer_expert;
        const int available = row[donor_rank * experts];
        int inclusive = available;
        const unsigned mask = 0xffffffffu >> (32 - ranks);
        for (int offset = 1; offset < ranks; offset *= 2) {
          const int previous = __shfl_up_sync(mask, inclusive, offset, ranks);
          if (thread >= offset) inclusive += previous;
        }
        const int take = min(available, max(0, transfer_count - (inclusive - available)));
        row[donor_rank * experts] -= take;
        row[receiver_rank * experts] += take;
      }
      __syncthreads();
      if (thread == 0) {
        rank_expert_loads[donor_rank * experts + transfer_expert] -= transfer_count;
        rank_expert_loads[receiver_rank * experts + transfer_expert] += transfer_count;
        expert_rank_masks[transfer_expert] |= 1u << receiver_rank;
        remaining_deficit -= transfer_count;
      }
      __syncthreads();
    }
    if (thread == 0) {
      rank_loads[donor_rank] -= receiver_deficit - remaining_deficit;
      rank_loads[receiver_rank] += receiver_deficit - remaining_deficit;
    }
    if (__syncthreads_or(thread == 0 && remaining_deficit != 0)) break;
  }
  __syncthreads();
}

}  // namespace infiepflow::planner
