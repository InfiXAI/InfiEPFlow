#pragma once

#include "../placement_config.cuh"

// Each warp fills one destination using the same seed replica masks.
namespace infiepflow::planner::capacity_affinity {

__device__ __forceinline__ bool better_ratio(long long numerator, int denominator, int expert,
                                             long long best, int divisor, int winner) {
  const long long left = numerator * divisor;
  const long long right = best * denominator;
  return left > right || (left == right && expert < winner);
}

__device__ void fill_rank(int rank, PlannerGeometry geometry, const int* counts, const int* pair,
                          const unsigned* seed_rank_masks, int topk, int replica_budget,
                          int* rank_masks) {
  const int ranks = geometry.ranks, experts = geometry.experts;
  const int experts_per_lane = experts / 32;
  constexpr int max_experts_per_lane = kMaxExperts / 32;
  const int lane = threadIdx.x % 32;
  const unsigned bit = 1u << rank;
  const int scale = max(1, ranks * (topk - 1));
  bool resident[max_experts_per_lane];
  int multiplicity[max_experts_per_lane];
  long long affinity[max_experts_per_lane]{};
  int used = 0;
  #pragma unroll
  for (int i = 0; i < max_experts_per_lane; ++i) {
    if (i >= experts_per_lane) break;
    const int e = lane + i * 32;
    resident[i] = bool(seed_rank_masks[e] & bit);
    multiplicity[i] = __popc(seed_rank_masks[e]);
    used += resident[i];
  }
  for (int offset = 16; offset; offset /= 2)
    used += __shfl_down_sync(0xffffffffu, used, offset);
  const int additions = geometry.masters_per_rank() + replica_budget -
                        __shfl_sync(0xffffffffu, used, 0);
  if (additions > 0) {
    for (int j = 0; j < experts; ++j) {
      if (!(seed_rank_masks[j] & bit)) continue;
      #pragma unroll
      for (int i = 0; i < max_experts_per_lane; ++i) {
        if (i >= experts_per_lane) break;
        affinity[i] += pair[j * experts + lane + i * 32];
      }
    }
    for (int step = 0; step < additions; ++step) {
      long long best_numerator = -1;
      int best_denominator = 1;
      int winner = experts;
      #pragma unroll
      for (int i = 0; i < max_experts_per_lane; ++i) {
        if (i >= experts_per_lane) break;
        const int e = lane + i * 32;
        // Compare (count * scale + affinity) / copies. The common positive
        // scale cancels; compare cross products using int64.
        const long long value = resident[i] ? -1 :
            static_cast<long long>(counts[rank * experts + e]) * scale + affinity[i];
        const int divisor = resident[i] ? 1 : multiplicity[i];
        if (better_ratio(value, divisor, e, best_numerator, best_denominator, winner))
          best_numerator = value, best_denominator = divisor, winner = e;
      }
      for (int offset = 16; offset; offset /= 2) {
        const int e = __shfl_down_sync(0xffffffffu, winner, offset);
        const long long other = __shfl_down_sync(0xffffffffu, best_numerator, offset);
        const int divisor = __shfl_down_sync(0xffffffffu, best_denominator, offset);
        if (lane + offset < 32 && better_ratio(other, divisor, e,
                                              best_numerator, best_denominator, winner))
          best_numerator = other, best_denominator = divisor, winner = e;
      }
      winner = __shfl_sync(0xffffffffu, winner, 0);
      best_numerator = __shfl_sync(0xffffffffu, best_numerator, 0);
      if (best_numerator <= 0) break;
      #pragma unroll
      for (int i = 0; i < max_experts_per_lane; ++i) {
        if (i >= experts_per_lane) break;
        const int e = lane + i * 32;
        resident[i] |= e == winner;
        affinity[i] += pair[winner * experts + e];
      }
    }
  }
  #pragma unroll
  for (int i = 0; i < max_experts_per_lane; ++i) {
    if (i >= experts_per_lane) break;
    rank_masks[rank * experts + lane + i * 32] = resident[i] ? int(bit) : 0;
  }
}

}  // namespace infiepflow::planner::capacity_affinity


namespace infiepflow::planner {

struct ReplicaScore {
  long long numerator;
  int denominator;
  int expert;
};

__device__ __forceinline__ ReplicaScore best_replica_score(ReplicaScore a, ReplicaScore b) {
  const long long left = a.numerator * b.denominator;
  const long long right = b.numerator * a.denominator;
  return left > right || (left == right && a.expert < b.expert) ? a : b;
}

// Fill in ascending (slot level, rank) order. Each new replica updates the
// affinity and copy count used by later slot choices in this CTA.
__device__ void fill_replicas_in_slot_order(
    const int* expert_counts, const int* expert_pairs, unsigned* expert_rank_masks,
    int topk, int* used_slots, int* destination_order, int* affinity,
    int* resident_experts, PlannerGeometry geometry) {
  const int ranks = geometry.ranks, experts = geometry.experts;
  const int control_threads = geometry.control_threads();
  const int warps = control_threads / 32, slots_per_rank = geometry.slots_per_rank();
  constexpr int max_warps = PlannerGeometry{kMaxRanks, kMaxExperts}.control_threads() / 32;
  __shared__ ReplicaScore warp_scores[2][max_warps];
  __shared__ int free_slots;
  const int thread = threadIdx.x, warp = thread / 32, lane = thread % 32;
  const bool owns_expert = thread < experts;
  const int scale = max(1, ranks * (topk - 1));

  // List each rank's seed experts in ascending ID and count its occupied slots.
  for (int rank = warp; rank < ranks; rank += warps) {
    int count = 0;
    for (int base = 0; base < experts; base += 32) {
      const bool here = (expert_rank_masks[base + lane] >> rank) & 1u;
      const unsigned mask = __ballot_sync(0xffffffffu, here);
      const int position = count + __popc(mask & ((1u << lane) - 1));
      if (here) resident_experts[rank * slots_per_rank + position] = base + lane;
      count += __popc(mask);
    }
    if (lane == 0) used_slots[rank] = count;
  }
  __syncthreads();

  if (thread < ranks) {
    for (int level = used_slots[thread]; level < slots_per_rank; ++level) {
      int position = 0;
      for (int rank = 0; rank < ranks; ++rank)
        position += max(0, level - used_slots[rank]) + (rank < thread && used_slots[rank] <= level);
      destination_order[position] = thread;
    }
  }
  if (thread == 0) {
    int total = 0;
    for (int rank = 0; rank < ranks; ++rank) total += slots_per_rank - used_slots[rank];
    free_slots = total;
  }
  for (int i = thread; i < ranks * experts; i += control_threads) {
    const int rank = i / experts, expert = i % experts;
    int value = 0;
    for (int slot = 0; slot < used_slots[rank]; ++slot) {
      const int resident = resident_experts[rank * slots_per_rank + slot];
      value += expert_pairs[resident * experts + expert];
    }
    affinity[i] = value;
  }
  unsigned rank_mask = owns_expert ? expert_rank_masks[thread] : 0u;
  __syncthreads();

  const int additions = free_slots;
  int destination_rank = additions > 0 ? destination_order[0] : 0;
  int demand = owns_expert && additions > 0 ? expert_counts[destination_rank * experts + thread] : 0;
  for (int step = 0; step < additions; ++step) {
    ReplicaScore option{-1, 1, experts};
    if (owns_expert && !(rank_mask & (1u << destination_rank)))
      option = {static_cast<long long>(demand) * scale + affinity[destination_rank * experts + thread],
                __popc(rank_mask), thread};
    #pragma unroll
    for (int offset = 16; offset; offset /= 2) {
      const ReplicaScore other{__shfl_down_sync(0xffffffffu, option.numerator, offset),
                               __shfl_down_sync(0xffffffffu, option.denominator, offset),
                               __shfl_down_sync(0xffffffffu, option.expert, offset)};
      option = best_replica_score(option, other);
    }
    // Alternate buffers so the next step can publish before all warps finish reading this one.
    if (lane == 0) warp_scores[step & 1][warp] = option;
    const bool has_next = step + 1 < additions;
    const int next_destination = has_next ? destination_order[step + 1] : destination_rank;
    const int next_demand = owns_expert && has_next ? expert_counts[next_destination * experts + thread] : 0;
    __syncthreads();
    ReplicaScore winner = warp_scores[step & 1][0];
    #pragma unroll
    for (int w = 1; w < max_warps; ++w) {
      if (w >= warps) break;
      winner = best_replica_score(winner, warp_scores[step & 1][w]);
    }
    const int expert = winner.expert;
    if (thread == expert) rank_mask |= 1u << destination_rank;
    if (owns_expert) affinity[destination_rank * experts + thread] += expert_pairs[expert * experts + thread];
    destination_rank = next_destination;
    demand = next_demand;
  }
  if (owns_expert) expert_rank_masks[thread] = rank_mask;
  __syncthreads();
}

}  // namespace infiepflow::planner

namespace infiepflow::planner::demand_fill {

__device__ __forceinline__ void fill(const int* counts, const unsigned* expert_rank_masks,
    const int* used, int* masks, PlannerGeometry geometry) {
  const int slots_per_rank = geometry.slots_per_rank(), experts = geometry.experts;
  const int expert_key_bits = experts <= 256 ? 8 : 16;
  const int expert_key_mask = (1 << expert_key_bits) - 1;
  const int target = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (target >= geometry.ranks) return;
  const int per_lane = experts / 32;
  constexpr int max_per_lane = kMaxExperts / 32;
  unsigned resident[max_per_lane];
  int demand_value[max_per_lane];
  #pragma unroll
  for (int i = 0; i < max_per_lane; ++i) {
    if (i >= per_lane) break;
    const int e = lane + i * 32;
    resident[i] = expert_rank_masks[e] & (1u << target);
    demand_value[i] = counts[target * experts + e];
  }
  const int additions = slots_per_rank - used[target];
  for (int step = 0; step < additions; ++step) {
    long long best = -1;
    #pragma unroll
    for (int i = 0; i < max_per_lane; ++i) {
      if (i >= per_lane) break;
      const int e = lane + i * 32;
      const int value = resident[i] ? -1 : demand_value[i];
      const long long key = (int64_t(value + 1) << expert_key_bits) | (expert_key_mask - e);
      best = max(best, key);
    }
    for (int offset = 16; offset; offset /= 2)
      best = max(best, __shfl_down_sync(0xffffffffu, best, offset));
    const int winner = expert_key_mask - int(__shfl_sync(0xffffffffu, best, 0) & expert_key_mask);
    #pragma unroll
    for (int i = 0; i < max_per_lane; ++i) {
      if (i >= per_lane) break;
      if (lane + i * 32 == winner) resident[i] |= 1u << target;
    }
  }
  #pragma unroll
  for (int i = 0; i < max_per_lane; ++i) {
    if (i >= per_lane) break;
    masks[target * experts + lane + i * 32] = int(resident[i]);
  }
}

}  // namespace infiepflow::planner::demand_fill

namespace infiepflow::planner {

__device__ __forceinline__ void fill_replica_slots(
    const int* expert_counts, const int* expert_pairs, int topk, CandidateKind kind,
    unsigned* expert_rank_masks, int* used_slots, int* destination_order, int* fill_workspace,
    int* resident_experts, PlannerGeometry geometry) {
  const int thread = threadIdx.x;
  const int R = geometry.ranks, E = geometry.experts;
  const int masters_per_rank = geometry.masters_per_rank();
  if (kind == CandidateKind::MasterCoordinated || kind == CandidateKind::SeedCoordinated) {
    fill_replicas_in_slot_order(
        expert_counts, expert_pairs, expert_rank_masks, topk, used_slots, destination_order,
        fill_workspace, resident_experts, geometry);
    return;
  }

  // Independent fills read the seed and produce one mask row per rank.
  int* rank_fill_masks = fill_workspace;
  if (kind == CandidateKind::CapacityAffinity) {
    const int rank = thread / 32;
    if (rank < R)
      capacity_affinity::fill_rank(
          rank, geometry, expert_counts, expert_pairs, expert_rank_masks, topk, masters_per_rank,
          rank_fill_masks);
  } else {
    if (thread < R) {
      int used = 0;
      for (int expert = 0; expert < E; ++expert)
        used += bool(expert_rank_masks[expert] & (1u << thread));
      used_slots[thread] = used;
    }
    __syncthreads();
    demand_fill::fill(expert_counts, expert_rank_masks, used_slots, rank_fill_masks, geometry);
  }
  __syncthreads();
  if (thread < E) {
    unsigned merged = 0;
    for (int rank = 0; rank < R; ++rank) merged |= unsigned(rank_fill_masks[rank * E + thread]);
    expert_rank_masks[thread] = merged;
  }
  __syncthreads();
}

}  // namespace infiepflow::planner
