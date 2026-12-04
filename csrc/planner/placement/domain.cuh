#pragma once

#include <cuda/atomic>
#include "../placement_config.cuh"

namespace infiepflow::planner {

struct DomainSplit {
  unsigned first_domain_mask;

  __device__ unsigned members(int domain, int ranks) const {
    return domain == 0 ? first_domain_mask : ((1u << ranks) - 1u) ^ first_domain_mask;
  }

  __device__ int domain_of(int rank) const {
    return (first_domain_mask & (1u << rank)) ? 0 : 1;
  }
};

__host__ __device__ constexpr DomainSplit fixed_domain_split(PlannerGeometry geometry) {
  return {(1u << geometry.domain_width()) - 1u};
}

// Every expert keeps its master and gets one replica in the opposite domain.
// domain_demand[domain, expert] counts edges from sources within the domain.
template <bool FixedSplit>
__device__ __forceinline__ bool build_domain_seed(
    const int* expert_counts, DomainSplit split, int max_rank_load,
    unsigned* expert_rank_masks, int* domain_demand, int* rank_loads, int* expert_order,
    PlannerGeometry geometry) {
  const int R = geometry.ranks, E = geometry.experts, domain_width = geometry.domain_width();
  const int masters_per_rank = geometry.masters_per_rank();
  const int experts_per_domain = E / 2;
  const int thread = threadIdx.x;
  int demand_first = 0, demand_second = 0;
  if (thread < E) {
    for (int source = 0; source < R; ++source) {
      const int count = expert_counts[source * E + thread];
      const int domain = FixedSplit ? source / domain_width : split.domain_of(source);
      if (domain == 0) demand_first += count;
      else demand_second += count;
    }
    domain_demand[thread] = demand_first;
    domain_demand[E + thread] = demand_second;
    expert_rank_masks[thread] = 1u << (thread / masters_per_rank);
  }
  // Two copies together can serve at most twice the rank cap.
  if (__syncthreads_or(int64_t(demand_first) + demand_second > 2LL * max_rank_load)) return false;

  if (thread < E) {
    const int home_rank = thread / masters_per_rank;
    const int home_domain = FixedSplit ? home_rank / domain_width : split.domain_of(home_rank);
    const int replica_domain = home_domain ^ 1;
    const int* demand = domain_demand + replica_domain * E;
    const int edges = demand[thread];
    int position = 0;
    // Rank foreign experts by decreasing demand, then increasing expert ID.
    if constexpr (FixedSplit) {
      const int begin = home_domain * experts_per_domain;
      for (int expert = begin; expert < begin + experts_per_domain; ++expert)
        position += demand[expert] > edges || (demand[expert] == edges && expert < thread);
    } else {
      for (unsigned ranks = split.members(home_domain, R); ranks; ranks &= ranks - 1) {
        const int begin = (__ffs(ranks) - 1) * masters_per_rank;
        for (int expert = begin; expert < begin + masters_per_rank; ++expert)
          position += demand[expert] > edges || (demand[expert] == edges && expert < thread);
      }
    }
    expert_order[replica_domain * experts_per_domain + position] = thread;
  }
  __syncthreads();

  if (thread < R) {
    // Each half of the rank lanes runs one LPT queue. The two queues update
    // disjoint experts. A rank needs a free replica slot to enter the minimum.
    const int domain = thread / domain_width, member = thread % domain_width;
    int rank = thread;
    if constexpr (!FixedSplit) {
      unsigned ranks = split.members(domain, R);
      for (int previous = 0; previous < member; ++previous) ranks &= ranks - 1;
      rank = __ffs(ranks) - 1;
    }
    const int* demand = domain_demand + domain * E;
    int load = 0, replicas_used = 0;
    for (int expert = rank * masters_per_rank; expert < (rank + 1) * masters_per_rank; ++expert)
      load += demand[expert];
    const unsigned active_lanes = (1u << R) - 1u;
    for (int position = 0; position < experts_per_domain; ++position) {
      long long key = replicas_used < masters_per_rank ? int64_t(load) * R + rank
                                                       : 0x7fffffffffffffffLL;
      for (int distance = domain_width / 2; distance; distance /= 2) {
        const long long other = __shfl_down_sync(active_lanes, key, distance, domain_width);
        if (member + distance < domain_width) key = min(key, other);
      }
      const int target = __shfl_sync(active_lanes, key, 0, domain_width) % R;
      const int expert = expert_order[domain * experts_per_domain + position];
      if (rank == target) {
        expert_rank_masks[expert] |= 1u << rank;
        ++replicas_used;
        load += demand[expert];
      }
    }
    rank_loads[rank] = load;
  }
  __syncthreads();
  return true;
}

// Of choose(7, 3) unordered 4+4 splits, rank 0 is always in the first domain.
// The fixed split already has its own candidate.
constexpr int kAlternateDomainSplits = 34;
struct AlternateDomainMasks {
  unsigned masks[kAlternateDomainSplits];
};

constexpr AlternateDomainMasks alternate_domain_masks() {
  AlternateDomainMasks result{};
  int next = 0;
  constexpr PlannerGeometry ep8{kMaxRanks, kMaxExperts};
  for (unsigned mask = fixed_domain_split(ep8).first_domain_mask + 2; mask < (1u << ep8.ranks); mask += 2) {
    int members = 0;
    for (int rank = 0; rank < ep8.ranks; ++rank) members += (mask >> rank) & 1u;
    if (members == ep8.domain_width()) result.masks[next++] = mask;
  }
  return result;
}

__device__ __constant__ AlternateDomainMasks kAlternateDomainMasks = alternate_domain_masks();

struct DomainSplitScore {
  int excess_edges;
  int peak_remote_edges;
  unsigned mask;

  __device__ bool better_than(DomainSplitScore other) const {
    if (excess_edges != other.excess_edges) return excess_edges < other.excess_edges;
    if (peak_remote_edges != other.peak_remote_edges) return peak_remote_edges < other.peak_remote_edges;
    return mask < other.mask;
  }
};

struct DomainSplitTrial {
  DomainSplitScore score;
  unsigned expert_rank_masks[kMaxExperts];
};

struct DomainSplitSearch {
  DomainSplitTrial trials[kAlternateDomainSplits];
  int completed_trials;
};

// Rank the initial placements from edge counts. The later assignment stage
// measures distinct token destinations, including any quota repair.
__device__ __forceinline__ void score_domain_split(
    const int* expert_counts, DomainSplit split, int max_rank_load,
    const unsigned* expert_rank_masks, const int* domain_demand, const int* rank_loads,
    int* rank_remote_peaks, DomainSplitTrial& trial, PlannerGeometry geometry) {
  const int R = geometry.ranks, E = geometry.experts;
  const int thread = threadIdx.x, rank = thread / 32, lane = thread % 32;
  if (rank < R) {
    const int* demand = domain_demand + split.domain_of(rank) * E;
    int sent = 0, received = 0;
    for (int expert = lane; expert < E; expert += 32) {
      const int local = expert_counts[rank * E + expert];
      if (expert_rank_masks[expert] & (1u << rank))
        received += demand[expert] - local;
      else
        sent += local;
    }
    for (int distance = 16; distance; distance /= 2) {
      sent += __shfl_down_sync(0xffffffffu, sent, distance);
      received += __shfl_down_sync(0xffffffffu, received, distance);
    }
    if (lane == 0) rank_remote_peaks[rank] = max(sent, received);
  }
  if (thread < E) trial.expert_rank_masks[thread] = expert_rank_masks[thread];
  __syncthreads();
  if (thread == 0) {
    int excess = 0, peak = 0;
    for (int rank = 0; rank < R; ++rank) {
      excess += max(0, rank_loads[rank] - max_rank_load);
      peak = max(peak, rank_remote_peaks[rank]);
    }
    trial.score = {excess, peak, split.first_domain_mask};
  }
}

namespace domain_refinement {

// Swaps stay within one fixed domain, with one copy of each expert per domain.
struct DomainSwapGeometry {
  int masters, width;

  // Enumerate only left < right while retaining the canonical option ID used
  // to break gain ties. Slot-pair ordering within each rank pair is unchanged.
  __device__ int options() const { return width * width * masters * masters; }
  __device__ int useful_options() const { return width * (width - 1) / 2 * masters * masters; }
  __device__ int canonical_rank_pair(int pair) const {
    for (int left = 0; left < width - 1; ++left) {
      const int row = width - left - 1;
      if (pair < row) return left * width + left + 1 + pair;
      pair -= row;
    }
    return width * width;  // Sentinel for an out-of-range index.
  }

  __device__ int left(int group, int option) const {
    return group * width + option / (width * masters * masters);
  }
  __device__ int right(int group, int option) const {
    return group * width + (option / (masters * masters)) % width;
  }
  __device__ int slot_a(int group, int option) const {
    return left(group, option) * masters + (option / masters) % masters;
  }
  __device__ int slot_b(int group, int option) const {
    return right(group, option) * masters + option % masters;
  }
};

constexpr int kDomains = 2;
constexpr int kRefinements = 2;
constexpr int kBlocksPerRefinement = 16;
constexpr int kRefinementThreads = 512;
constexpr int kRepackRounds = 4;
constexpr int kWorkersPerDomain = kBlocksPerRefinement / kDomains;
static_assert(kBlocksPerRefinement % kDomains == 0 && kRefinementThreads % 32 == 0);

constexpr int refinement_shared_bytes(PlannerGeometry geometry) {
  const int width = geometry.domain_width(), experts = geometry.experts;
  return (experts + width * geometry.masters_per_rank() + 2 * width + width * experts) * sizeof(int);
}

enum class RefinementKind { Balanced, Free };

struct Seed {
  unsigned expert_rank_masks[kMaxExperts];
  int domain_demand[2 * kMaxExperts];
  int rank_loads[kMaxRanks];
  int replicas[kMaxExperts];
};

struct SwapState {
  unsigned expert_rank_masks[kMaxExperts];
  int replicas[kMaxExperts];
  int initial_affinity[kMaxRanks * kMaxExperts];
  long long worker_best[kBlocksPerRefinement];
  int arrivals[kDomains], epoch[kDomains], done[kDomains];
  int left_rank[kDomains], right_rank[kDomains], left_expert[kDomains], right_expert[kDomains];
  int improving[kDomains];
};

struct Refinement {
  Seed seed;
  SwapState swaps;
  int seed_ready;
  int has_seed;
};

struct Workspace {
  Refinement refinements[kRefinements];
};

__device__ void wait(int& value) {
  if (threadIdx.x == 0) {
    cuda::atomic_ref<int, cuda::thread_scope_device> flag(value);
    while (flag.load(cuda::memory_order_acquire) == 0) __nanosleep(64);
  }
  __syncthreads();
}

__device__ void publish(int& value, int next = 1) {
  cuda::atomic_ref<int, cuda::thread_scope_device>(value).store(next, cuda::memory_order_release);
}

__device__ void publish_seed(Refinement& refinement, const unsigned* expert_rank_masks,
                            const int* domain_demand, const int* rank_loads, bool check_rank_loads,
                            PlannerGeometry geometry) {
  const int R = geometry.ranks, E = geometry.experts, masters = geometry.masters_per_rank();
  Seed& seed = refinement.seed;
  const int thread = threadIdx.x;
  if (thread < E) {
    seed.expert_rank_masks[thread] = expert_rank_masks[thread];
    if (check_rank_loads) {
      seed.domain_demand[thread] = domain_demand[thread];
      seed.domain_demand[E + thread] = domain_demand[E + thread];
    }
  }
  if (thread < R) {
    if (check_rank_loads) seed.rank_loads[thread] = rank_loads[thread];
    int next = 0;
    for (int expert = 0; expert < E; ++expert)
      if (expert / masters != thread && (expert_rank_masks[expert] & (1u << thread)))
        seed.replicas[thread * masters + next++] = expert;
  }
  __syncthreads();
  if (thread == 0) {
    refinement.has_seed = 1;
    publish(refinement.seed_ready);
  }
}

__device__ void commit_best_swap(SwapState& state, int domain, DomainSwapGeometry swaps) {
  long long best = 0;
  for (int worker = 0; worker < kWorkersPerDomain; ++worker)
    best = max(best, state.worker_best[domain * kWorkersPerDomain + worker]);
  state.improving[domain] = best != 0;
  if (!best) return;
  const int option = swaps.options() - int(best & 0xffffffffLL);
  const int left = swaps.left(domain, option), right = swaps.right(domain, option);
  const int a = swaps.slot_a(domain, option), b = swaps.slot_b(domain, option);
  const int expert = state.replicas[a], other = state.replicas[b];
  state.left_rank[domain] = left;
  state.right_rank[domain] = right;
  state.left_expert[domain] = expert;
  state.right_expert[domain] = other;
  state.replicas[a] = other;
  state.replicas[b] = expert;
  state.expert_rank_masks[expert] = (state.expert_rank_masks[expert] & ~(1u << left)) | (1u << right);
  state.expert_rank_masks[other] = (state.expert_rank_masks[other] & ~(1u << right)) | (1u << left);
}

// The last worker in this domain publishes the winner and releases the others.
template <bool CommitSwap>
__device__ void finish_worker_round(SwapState& state, int domain, int phase, DomainSwapGeometry swaps) {
  __syncthreads();
  if (threadIdx.x == 0) {
    cuda::atomic_ref<int, cuda::thread_scope_device> arrivals(state.arrivals[domain]);
    const int ticket = arrivals.fetch_add(1, cuda::memory_order_acq_rel);
    if (ticket % kWorkersPerDomain == kWorkersPerDomain - 1) {
      if constexpr (CommitSwap) commit_best_swap(state, domain, swaps);
      publish(state.epoch[domain], phase + 1);
    } else {
      cuda::atomic_ref<int, cuda::thread_scope_device> epoch(state.epoch[domain]);
      while (epoch.load(cuda::memory_order_acquire) < phase + 1) __nanosleep(64);
    }
  }
  __syncthreads();
}

__device__ void refine(Refinement& refinement, const int* expert_pairs, int max_rank_load,
                       RefinementKind kind, int block, PlannerGeometry geometry) {
  const int E = geometry.experts, masters = geometry.masters_per_rank(), width = geometry.domain_width();
  const DomainSwapGeometry swaps{masters, width};
  const int thread = threadIdx.x;
  const int domain = block / kWorkersPerDomain, worker = block % kWorkersPerDomain;
  const int index = worker * kRefinementThreads + thread;
  constexpr int stride = kWorkersPerDomain * kRefinementThreads;
  const int rank_begin = domain * width, slot_begin = rank_begin * masters;
  const bool check_rank_loads = kind == RefinementKind::Balanced;
  SwapState& state = refinement.swaps;
  const Seed& seed = refinement.seed;
  wait(refinement.seed_ready);
  if (!refinement.has_seed) return;

  // Workers initialize only their domain's rows and its foreign experts.
  for (int expert = index; expert < E; expert += stride) {
    const unsigned replica = seed.expert_rank_masks[expert] & ~(1u << (expert / masters));
    if ((__ffs(replica) - 1) / width == domain)
      state.expert_rank_masks[expert] = seed.expert_rank_masks[expert];
  }
  for (int slot = index; slot < width * masters; slot += stride)
    state.replicas[slot_begin + slot] = seed.replicas[slot_begin + slot];
  for (int i = index; i < width * E; i += stride) {
    const int rank = rank_begin + i / E, expert = i % E;
    int affinity = 0;
    for (int slot = 0; slot < masters; ++slot) {
      affinity += expert_pairs[(rank * masters + slot) * E + expert];
      affinity += expert_pairs[seed.replicas[rank * masters + slot] * E + expert];
    }
    state.initial_affinity[rank_begin * E + i] = affinity;
  }
  finish_worker_round<false>(state, domain, 0, swaps);

  // All workers cache their domain's evolving replica rows in shared memory.
  extern __shared__ int worker_workspace[];
  int* demand = worker_workspace;
  int* replicas = demand + E;
  int* loads = replicas + width * masters;
  int* load_limits = loads + width;
  int* affinity = load_limits + width;
  for (int slot = thread; slot < width * masters; slot += kRefinementThreads)
    replicas[slot] = seed.replicas[slot_begin + slot];
  if (check_rank_loads) {
    for (int expert = thread; expert < E; expert += kRefinementThreads)
      demand[expert] = seed.domain_demand[domain * E + expert];
    if (thread < width) {
      loads[thread] = seed.rank_loads[rank_begin + thread];
      load_limits[thread] = max(loads[thread], max_rank_load);
    }
  }
  for (int i = thread; i < width * E; i += kRefinementThreads)
    affinity[i] = state.initial_affinity[rank_begin * E + i];
  __syncthreads();

  __shared__ long long warp_best[kRefinementThreads / 32];
  const int slot_pairs = masters * masters;
  const int options = swaps.options(), useful_options = swaps.useful_options();
  for (int round = 0; round < kRepackRounds; ++round) {
    long long best = 0;
    for (int compact = index; compact < useful_options; compact += stride) {
      const int compact_pair = compact / slot_pairs;
      const int slots = compact - compact_pair * slot_pairs;
      const int pair = swaps.canonical_rank_pair(compact_pair);
      const int left = pair / width, right = pair % width;
      const int expert = replicas[left * masters + slots / masters];
      const int other = replicas[right * masters + slots % masters];
      if (check_rank_loads) {
        const int delta = demand[other] - demand[expert];
        if (loads[left] + delta > load_limits[left] || loads[right] - delta > load_limits[right]) continue;
      }
      const int gain = affinity[right * E + expert] - affinity[left * E + expert]
                     + affinity[left * E + other] - affinity[right * E + other]
                     - 2 * expert_pairs[expert * E + other];
      if (gain > 0)
        best = max(best, (static_cast<long long>(gain) << 32) | (options - (pair * slot_pairs + slots)));
    }
    for (int offset = 16; offset; offset /= 2)
      best = max(best, __shfl_down_sync(0xffffffffu, best, offset));
    if (thread % 32 == 0) warp_best[thread / 32] = best;
    __syncthreads();
    if (thread == 0) {
      long long value = 0;
      for (int warp = 0; warp < kRefinementThreads / 32; ++warp) value = max(value, warp_best[warp]);
      state.worker_best[block] = value;
    }
    finish_worker_round<true>(state, domain, round + 1, swaps);
    if (!state.improving[domain]) break;
    const int left = state.left_rank[domain], right = state.right_rank[domain];
    const int expert = state.left_expert[domain], other = state.right_expert[domain];
    if (thread == 0 && check_rank_loads) {
      const int delta = demand[other] - demand[expert];
      loads[left - rank_begin] += delta;
      loads[right - rank_begin] -= delta;
    }
    for (int slot = thread; slot < width * masters; slot += kRefinementThreads) {
      const int value = replicas[slot];
      if (value == expert) replicas[slot] = other;
      else if (value == other) replicas[slot] = expert;
    }
    for (int e = thread; e < E; e += kRefinementThreads) {
      const int delta = expert_pairs[other * E + e] - expert_pairs[expert * E + e];
      affinity[(left - rank_begin) * E + e] += delta;
      affinity[(right - rank_begin) * E + e] -= delta;
    }
    __syncthreads();
  }
  if (worker == 0 && thread == 0) publish(state.done[domain]);
}

}  // namespace domain_refinement

__device__ __forceinline__ bool build_fixed_domain_placement(
    const int* expert_counts, int max_rank_load, CandidateKind kind,
    domain_refinement::Workspace& workspace, unsigned* expert_rank_masks,
    int* domain_demand, int* rank_loads, int* expert_order, PlannerGeometry geometry) {
  const bool has_seed = build_domain_seed<true>(
      expert_counts, fixed_domain_split(geometry), max_rank_load, expert_rank_masks,
      domain_demand, rank_loads, expert_order, geometry);
  if (kind == CandidateKind::Domain) return has_seed;

  const int refinement_id = kind == CandidateKind::BalancedDomain ? 0 : 1;
  auto& refinement = workspace.refinements[refinement_id];
  if (!has_seed) {
    if (threadIdx.x == 0) domain_refinement::publish(refinement.seed_ready);
    return false;
  }
  domain_refinement::publish_seed(refinement, expert_rank_masks,
                                  domain_demand, rank_loads, kind == CandidateKind::BalancedDomain, geometry);
  for (int domain = 0; domain < domain_refinement::kDomains; ++domain)
    domain_refinement::wait(refinement.swaps.done[domain]);
  if (threadIdx.x < geometry.experts)
    expert_rank_masks[threadIdx.x] = refinement.swaps.expert_rank_masks[threadIdx.x];
  return true;
}

__device__ __forceinline__ bool build_adaptive_domain_placement(
    const int* expert_counts, int max_rank_load, int trial_id, DomainSplitSearch& search,
    DomainSplit& split, unsigned* expert_rank_masks, int* domain_demand,
    int* rank_loads, int* expert_order, PlannerGeometry geometry) {
  split = {kAlternateDomainMasks.masks[trial_id]};
  if (!build_domain_seed<false>(expert_counts, split, max_rank_load,
        expert_rank_masks, domain_demand, rank_loads, expert_order, geometry))
    return false;
  score_domain_split(expert_counts, split, max_rank_load, expert_rank_masks,
                     domain_demand, rank_loads, expert_order,
                     search.trials[trial_id], geometry);

  __shared__ bool last_trial;
  __shared__ int winner;
  const int thread = threadIdx.x;
  if (thread == 0) {
    cuda::atomic_ref<int, cuda::thread_scope_device> completed(search.completed_trials);
    // The last trial acquires all results and writes the adaptive candidate.
    last_trial = completed.fetch_add(1, cuda::memory_order_acq_rel) == kAlternateDomainSplits - 1;
  }
  __syncthreads();
  if (!last_trial) return false;

  if (thread < 32) {
    int best_index = thread;
    DomainSplitScore best = search.trials[thread].score;
    if (thread + 32 < kAlternateDomainSplits) {
      const DomainSplitScore extra = search.trials[thread + 32].score;
      if (extra.better_than(best)) {
        best = extra;
        best_index = thread + 32;
      }
    }
    constexpr unsigned warp = 0xffffffffu;
    for (int distance = 16; distance; distance /= 2) {
      const DomainSplitScore other{
          __shfl_down_sync(warp, best.excess_edges, distance),
          __shfl_down_sync(warp, best.peak_remote_edges, distance),
          __shfl_down_sync(warp, best.mask, distance)};
      const int other_index = __shfl_down_sync(warp, best_index, distance);
      if (other.better_than(best)) {
        best = other;
        best_index = other_index;
      }
    }
    if (thread == 0) winner = best_index;
  }
  __syncthreads();
  split = {kAlternateDomainMasks.masks[winner]};
  if (thread < geometry.experts) expert_rank_masks[thread] = search.trials[winner].expert_rank_masks[thread];
  return true;
}

}  // namespace infiepflow::planner
