#pragma once

#include "../placement_config.cuh"

namespace infiepflow::planner {

__device__ __forceinline__ void repair_rank_loads(
    int* quota, const unsigned* expert_rank_masks, int* rank_expert_loads, int* rank_loads,
    int* resident_experts, int* resident_counts, int max_rank_load,
    bool prefer_low_load_destinations, int max_rounds, int* source_order,
    int* moved_by_source, PlannerGeometry geometry) {
  const int thread = threadIdx.x, warp = thread / 32, lane = thread % 32;
  const int ranks = geometry.ranks, experts = geometry.experts;
  const int slots_per_rank = geometry.slots_per_rank();
  const int control_threads = geometry.control_threads();
  const int expert_tiles = (slots_per_rank + 31) / 32;
  constexpr int max_expert_tiles = (kMaxExperts + 31) / 32;
  __shared__ int transfer_capacity[kMaxRanks * kMaxRanks], path[kMaxRanks], path_size, amount;
  __shared__ int source_budget[kMaxRanks];
  __shared__ int parent[kMaxRanks], queue[kMaxRanks], load_order[kMaxRanks], load_position[kMaxRanks];
  __shared__ unsigned adjacent[kMaxRanks], underfull;
  // Placement is fixed: build compact resident lists in ascending expert order.
  if (thread < ranks) {
    int size = 0;
    for (int e = 0; e < experts; ++e)
      if (expert_rank_masks[e] & (1u << thread))
        resident_experts[thread * slots_per_rank + size++] = e;
    resident_counts[thread] = size;
  }
  // Publish the resident lists and skip the search for feasible quotas.
  const bool repairing = __syncthreads_or(thread < ranks && rank_loads[thread] > max_rank_load);
  for (int step = 0; repairing && step < max_rounds; ++step) {
    for (int cell = thread; cell < ranks * ranks; cell += control_threads) {
      const int u = cell / ranks, v = cell % ranks;
      // A transfer changes rank_expert_loads only on the previous augmenting path.
      // Placement is fixed during repair, so other transfer capacity rows remain
      // exact. Read the previous path before thread 0 overwrites it below.
      bool changed = step == 0;
      if (step > 0)
        for (int i = 0; i < path_size; ++i) changed |= path[i] == u;
      if (!changed) continue;
      int volume = 0;
      if (u != v)
        for (int j = 0; j < resident_counts[v]; ++j)
          volume += rank_expert_loads[u * experts + resident_experts[v * slots_per_rank + j]];
      transfer_capacity[cell] = volume;
    }
    // Stable (load, rank) order for the capacity search.
    if (prefer_low_load_destinations && thread < ranks) {
      long long key = int64_t(rank_loads[thread]) * ranks + thread;
      const unsigned mask = 0xffffffffu >> (32 - ranks);
      #pragma unroll
      for (int width = 2; width <= ranks; width *= 2) {
        #pragma unroll
        for (int stride = width / 2; stride; stride /= 2) {
          const long long other = __shfl_xor_sync(mask, key, stride, ranks);
          const bool lower = ((thread & width) == 0) == ((thread & stride) == 0);
          key = lower ? min(key, other) : max(key, other);
        }
      }
      const int rank = int(key % ranks);
      load_order[thread] = rank;
      load_position[rank] = thread;
    }
    __syncthreads();
    // Warps build adjacency masks in neighbor-priority order for the serial BFS.
    {
      const int to = lane < ranks ? (prefer_low_load_destinations ? load_order[lane] : lane) : 0;
      const unsigned free_mask = __ballot_sync(0xffffffffu, lane < ranks && rank_loads[to] < max_rank_load);
      if (thread == 0) underfull = free_mask;
      if (warp < ranks) {
        const bool reachable = lane < ranks && transfer_capacity[warp * ranks + to] > 0;
        const unsigned neighbors = __ballot_sync(0xffffffffu, reachable);
        if (lane == 0) adjacent[warp] = neighbors;
      }
    }
    __syncthreads();
    if (thread == 0) {
      int donor = 0;
      for (int r = 1; r < ranks; ++r) if (rank_loads[r] > rank_loads[donor]) donor = r;
      path_size = 0;
      if (rank_loads[donor] > max_rank_load) {
        int head = 0, tail = 1, receiver = -1;
        for (int r = 0; r < ranks; ++r) parent[r] = -1;
        parent[donor] = donor; queue[0] = donor;
        unsigned visited = 1u << (prefer_low_load_destinations ? load_position[donor] : donor);
        while (head < tail && receiver < 0) {
          const int from = queue[head++];
          unsigned neighbors = adjacent[from] & ~visited;
          while (neighbors) {
            const int i = __ffs(neighbors) - 1;
            const unsigned bit = 1u << i;
            neighbors &= neighbors - 1;
            const int to = prefer_low_load_destinations ? load_order[i] : i;
            visited |= bit;
            parent[to] = from;
            if (underfull & bit) { receiver = to; break; }
            queue[tail++] = to;
          }
        }
        if (receiver >= 0) {
          amount = min(rank_loads[donor] - max_rank_load, max_rank_load - rank_loads[receiver]);
          int r = receiver;
          path[path_size++] = r;
          while (r != donor) {
            amount = min(amount, transfer_capacity[parent[r] * ranks + r]);
            r = parent[r]; path[path_size++] = r;
          }
        }
      }
    }
    __syncthreads();
    if (path_size == 0) break;
    // Walk from receiver to donor so intermediates transfer their original
    // quota before receiving more from the previous rank.
    for (int edge = 0; edge + 1 < path_size; ++edge) {
      const int from = path[edge + 1], to = path[edge];
      if (thread < ranks) {
        // Moving quota to its source removes a remote edge. Moving it away
        // from its source adds one. Order the other sources by rank.
        const int position = thread == to ? 0 : thread == from ? ranks - 1
            : 1 + thread - (from < thread) - (to < thread);
        source_order[position] = thread;
      }
      __syncthreads();
      // One warp sums each source's transferable quota and keeps it for the move.
      int cached_quota[max_expert_tiles];
      if (warp < ranks) {
        const int source = source_order[warp];
        int volume = 0;
        #pragma unroll
        for (int tile = 0; tile < max_expert_tiles; ++tile) {
          if (tile >= expert_tiles) break;
          const int resident_index = lane + tile * 32;
          int available = 0;
          if (resident_index < resident_counts[to]) {
            const int expert = resident_experts[to * slots_per_rank + resident_index];
            available = quota[(source * ranks + from) * experts + expert];
          }
          cached_quota[tile] = available;
          volume += available;
        }
        for (int offset = 16; offset; offset /= 2)
          volume += __shfl_down_sync(0xffffffffu, volume, offset);
        if (lane == 0) source_budget[warp] = volume;
      }
      __syncthreads();
      if (thread < ranks) {
        const int available = source_budget[thread];
        int inclusive = available;
        const unsigned mask = 0xffffffffu >> (32 - ranks);
        for (int offset = 1; offset < ranks; offset *= 2) {
          const int value = __shfl_up_sync(mask, inclusive, offset, ranks);
          if (thread >= offset) inclusive += value;
        }
        source_budget[thread] = min(available, max(0, amount - (inclusive - available)));
      }
      __syncthreads();
      // Move quota in resident-list order and record each source's contribution.
      if (warp < ranks) {
        const int source = source_order[warp], budget = source_budget[warp];
        int prior_tiles_total = 0;
        #pragma unroll
        for (int tile = 0; tile < max_expert_tiles; ++tile) {
          if (tile >= expert_tiles) break;
          const int resident_index = tile * 32 + lane;
          const int available = budget ? cached_quota[tile] : 0;
          int inclusive = available;
          for (int offset = 1; offset < 32; offset *= 2) {
            const int value = __shfl_up_sync(0xffffffffu, inclusive, offset);
            if (lane >= offset) inclusive += value;
          }
          const int take = min(available, max(0, budget - prior_tiles_total - (inclusive - available)));
          if (take) {
            const int expert = resident_experts[to * slots_per_rank + resident_index];
            int* row = quota + source * ranks * experts + expert;
            row[from * experts] = available - take;
            row[to * experts] += take;
          }
          if (resident_index < resident_counts[to])
            moved_by_source[warp * slots_per_rank + resident_index] = take;
          prior_tiles_total += __shfl_sync(0xffffffffu, inclusive, 31);
        }
      }
      __syncthreads();
      if (thread < resident_counts[to]) {
        const int e = resident_experts[to * slots_per_rank + thread];
        int total = 0;
        for (int i = 0; i < ranks; ++i)
          total += moved_by_source[i * slots_per_rank + thread];
        rank_expert_loads[from * experts + e] -= total;
        rank_expert_loads[to * experts + e] += total;
      }
      __syncthreads();
    }
    if (thread == 0) {
      rank_loads[path[path_size - 1]] -= amount;
      rank_loads[path[0]] += amount;
    }
    __syncthreads();
  }
}

}  // namespace infiepflow::planner
