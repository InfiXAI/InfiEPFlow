#pragma once

#include <cooperative_groups.h>
#include "balanced.cuh"
#include "domain.cuh"
#include "quota_repair.cuh"
#include "replica_fill.cuh"

namespace infiepflow::planner {

struct PlacementWorkspace {
  domain_refinement::Workspace domain_refinement;
  DomainSplitSearch split_search;
};

// One candidate's slice of the construct output. Quota layout coalesces
// expert reads within a warp. Only status 1 enters endpoint selection.
struct PlacementOutput {
  int* quota;                   // [source, destination, expert]
  int* status;                  // scalar
  int* expert_to_slot;           // [destination, expert]
  int* slot_to_expert;           // [2 * E]
  int* prefixes;                 // [expert, sorted destination] for the local source
  int* targets;                  // [expert, sorted destination] for the local source
};

enum class QuotaTarget { Master, SameDomain, LocalReplica };

__device__ __forceinline__ void initialize_quotas(
    const int* expert_counts, const unsigned* expert_rank_masks, int* quota,
    int* rank_expert_loads, int* rank_loads, QuotaTarget policy, DomainSplit split,
    PlannerGeometry geometry) {
  const int R = geometry.ranks, E = geometry.experts, control_threads = geometry.control_threads();
  const int thread = threadIdx.x, warp = thread / 32, lane = thread % 32;
  for (int i = thread; i < R * R * E; i += control_threads) quota[i] = 0;
  for (int i = thread; i < R * E; i += control_threads) rank_expert_loads[i] = 0;
  __syncthreads();

  const int masters_per_rank = geometry.masters_per_rank();
  // One thread owns an expert's quotas and load at every destination.
  if (thread < E) {
    for (int source = 0; source < R; ++source) {
      int target = thread / masters_per_rank;
      if (policy != QuotaTarget::Master) {
        unsigned eligible = expert_rank_masks[thread];
        if (policy == QuotaTarget::SameDomain) {
          const unsigned in_domain = eligible & split.members(split.domain_of(source), R);
          if (in_domain) eligible = in_domain;
        }
        target = eligible & (1u << source) ? source : __ffs(eligible) - 1;
      }
      const int count = expert_counts[source * E + thread];
      quota[(source * R + target) * E + thread] = count;
      rank_expert_loads[target * E + thread] += count;
    }
  }
  __syncthreads();

  if (warp < R) {
    int count = 0;
    for (int expert = lane; expert < E; expert += 32)
      count += rank_expert_loads[warp * E + expert];
    for (int distance = 16; distance; distance /= 2)
      count += __shfl_down_sync(0xffffffffu, count, distance);
    if (lane == 0) rank_loads[warp] = count;
  }
  __syncthreads();
}

// Warp 0 writes the slot maps while the other warps build the local-source
// quota ranges. Each group of R lanes sorts one expert's destination ranks.
__device__ __forceinline__ void write_assignment_prefixes(
    const int* source_quota, int* prefixes, int* targets, PlannerGeometry geometry) {
  const int R = geometry.ranks, E = geometry.experts;
  const int thread = threadIdx.x - 32;
  const int lane = thread % R;
  const unsigned mask = ((1u << R) - 1) << (thread % 32 / R * R);
  const int experts_per_round = (geometry.control_threads() - 32) / R;
  for (int expert = thread / R; expert < E; expert += experts_per_round) {
    const int quota = source_quota[lane * E + expert];
    // Descending quota, then ascending destination rank.
    long long key = (int64_t(0x7fffffff - quota) << 5) | lane;
    for (int width = 2; width <= R; width *= 2) {
      for (int stride = width / 2; stride; stride /= 2) {
        const long long other = __shfl_xor_sync(mask, key, stride, R);
        const bool lower = ((lane & width) == 0) == ((lane & stride) == 0);
        key = lower ? min(key, other) : max(key, other);
      }
    }
    int total = 0x7fffffff - int((key >> 5) & 0x7fffffffLL);
    for (int offset = 1; offset < R; offset *= 2) {
      const int previous = __shfl_up_sync(mask, total, offset, R);
      if (lane >= offset) total += previous;
    }
    prefixes[expert * R + lane] = total;
    targets[expert * R + lane] = int(key & 31);
  }
}

__device__ __forceinline__ void write_placement(
    const PlacementOutput& output, const unsigned* expert_rank_masks, const int* rank_loads,
    int max_rank_load, int source, PlannerGeometry geometry) {
  const int R = geometry.ranks, E = geometry.experts;
  const int thread = threadIdx.x;
  const int masters_per_rank = geometry.masters_per_rank(), slots_per_rank = geometry.slots_per_rank();
  const bool over_cap = __syncthreads_or(thread < R && rank_loads[thread] > max_rank_load);
  if (thread == 0) *output.status = over_cap ? 0 : 1;
  if (over_cap) return;

  if (thread < R) {
    int* expert_to_slot = output.expert_to_slot + thread * E;
    int* slot_to_expert = output.slot_to_expert + thread * slots_per_rank;
    for (int slot = 0; slot < slots_per_rank; ++slot) slot_to_expert[slot] = -1;
    int next_replica_slot = masters_per_rank;
    for (int expert = 0; expert < E; ++expert) {
      expert_to_slot[expert] = -1;
      if (expert_rank_masks[expert] & (1u << thread)) {
        const int slot = expert / masters_per_rank == thread
            ? expert % masters_per_rank : next_replica_slot++;
        expert_to_slot[expert] = thread * slots_per_rank + slot;
        slot_to_expert[slot] = expert;
      }
    }
  }
  if (thread >= 32)
    write_assignment_prefixes(output.quota + source * R * E, output.prefixes, output.targets, geometry);
}

constexpr int kRefinementBlockStart = kBaseCandidateCount;
constexpr int kSplitSearchBlockStart =
    kRefinementBlockStart + domain_refinement::kRefinements * domain_refinement::kBlocksPerRefinement;

struct PlacementLaunchConfig {
  int blocks, threads, shared_bytes;
};

constexpr PlacementLaunchConfig placement_launch_config(PlannerGeometry geometry) {
  const int blocks = kSplitSearchBlockStart + (geometry.ranks == 8 ? kAlternateDomainSplits : 0);
  const int control_threads = geometry.control_threads();
  const int control_bytes = ((5 + geometry.ranks) * geometry.experts + 3 * geometry.ranks) * sizeof(int);
  const int refinement_bytes = domain_refinement::refinement_shared_bytes(geometry);
  return {blocks, control_threads > domain_refinement::kRefinementThreads
              ? control_threads : domain_refinement::kRefinementThreads,
          control_bytes > refinement_bytes ? control_bytes : refinement_bytes};
}

constexpr int kMaxPlacementThreads = placement_launch_config({kMaxRanks, kMaxExperts}).threads;

// Input counts [R, E] and pairs [E, E] are shared by all candidate CTAs.
// Each base candidate has one control CTA. Other CTAs refine fixed-domain seeds
// and, for EP8, evaluate alternate domain splits.
__global__ __launch_bounds__(kMaxPlacementThreads) void build_placement_candidates(
    const int* expert_counts, int* candidate_quotas, int* candidate_status,
    int* expert_to_slot, int* slot_to_expert, int max_rank_load,
    const int* expert_pairs, int topk, PlacementWorkspace* workspace,
    int source, int* prefixes, int* targets, PlannerGeometry geometry) {
  const int R = geometry.ranks, E = geometry.experts;
  const int block = blockIdx.x, thread = threadIdx.x;
  if (block == 0) {
    if (thread < geometry.candidates()) candidate_status[thread] = 0;
    for (auto& refinement : workspace->domain_refinement.refinements) {
      if (thread == 0) {
        refinement.seed_ready = 0;
        refinement.has_seed = 0;
      }
      if (thread < domain_refinement::kDomains) {
        refinement.swaps.arrivals[thread] = 0;
        refinement.swaps.epoch[thread] = 0;
        refinement.swaps.done[thread] = 0;
      }
    }
    if (thread == 0 && R == 8) workspace->split_search.completed_trials = 0;
  }
  cooperative_groups::this_grid().sync();

  if (block >= kRefinementBlockStart && block < kSplitSearchBlockStart) {
    if (thread >= domain_refinement::kRefinementThreads) return;
    const int worker = block - kRefinementBlockStart;
    const int refinement_id = worker / domain_refinement::kBlocksPerRefinement;
    domain_refinement::refine(workspace->domain_refinement.refinements[refinement_id],
        expert_pairs, max_rank_load, static_cast<domain_refinement::RefinementKind>(refinement_id),
        worker % domain_refinement::kBlocksPerRefinement, geometry);
    return;
  }
  if (thread >= geometry.control_threads()) return;

  extern __shared__ int placement_storage[];
  auto* expert_rank_masks = reinterpret_cast<unsigned*>(placement_storage);
  int* rank_loads = placement_storage + E;
  int* source_order = rank_loads + R;
  int* rank_workspace = source_order + R;  // Used slots or resident counts.
  int* expert_workspace = rank_workspace + R;  // Domain demand or resident experts.
  int* order_workspace = expert_workspace + 2 * E;  // Expert order, destination order, or quotas moved.
  int* rank_expert_loads = order_workspace + 2 * E;

  const int candidate = block < kBaseCandidateCount
      ? block : static_cast<int>(CandidateKind::AdaptiveDomain);
  const auto kind = static_cast<CandidateKind>(candidate);
  const PlacementOutput output{
      candidate_quotas + candidate * R * R * E,
      candidate_status + candidate,
      expert_to_slot + candidate * R * E,
      slot_to_expert + candidate * 2 * E,
      prefixes + candidate * E * R,
      targets + candidate * E * R};

  DomainSplit split = fixed_domain_split(geometry);
  bool replica_fill = false;
  switch (kind) {
    case CandidateKind::Balanced:
    case CandidateKind::Demand:
    case CandidateKind::CapacityAffinity:
    case CandidateKind::MasterCoordinated:
    case CandidateKind::SeedCoordinated:
      initialize_master_masks(expert_rank_masks, geometry);
      if (kind != CandidateKind::MasterCoordinated) {
        initialize_quotas(expert_counts, expert_rank_masks, output.quota,
            rank_expert_loads, rank_loads, QuotaTarget::Master, split, geometry);
        balance_master_quotas(output.quota, expert_rank_masks, rank_expert_loads,
            rank_loads, source_order, geometry);
      }
      replica_fill = kind != CandidateKind::Balanced;
      if (replica_fill) {
        int* used_slots = rank_workspace;
        int* destination_order = order_workspace;
        int* fill_workspace = rank_expert_loads;
        fill_replica_slots(expert_counts, expert_pairs, topk, kind,
            expert_rank_masks, used_slots, destination_order, fill_workspace, expert_workspace, geometry);
      }
      break;
    case CandidateKind::Domain:
    case CandidateKind::BalancedDomain:
    case CandidateKind::FreeDomain:
      if (!build_fixed_domain_placement(
            expert_counts, max_rank_load, kind, workspace->domain_refinement,
            expert_rank_masks, expert_workspace, rank_loads, order_workspace, geometry)) return;
      break;
    case CandidateKind::AdaptiveDomain:
      if (!build_adaptive_domain_placement(
            expert_counts, max_rank_load, block - kSplitSearchBlockStart, workspace->split_search,
            split, expert_rank_masks, expert_workspace, rank_loads, order_workspace, geometry)) return;
      break;
  }

  if (kind != CandidateKind::Balanced) {
    const auto target = replica_fill ? QuotaTarget::LocalReplica : QuotaTarget::SameDomain;
    initialize_quotas(expert_counts, expert_rank_masks, output.quota, rank_expert_loads,
                      rank_loads, target, split, geometry);
    const int repair_rounds = kind == CandidateKind::FreeDomain ? R : 4 * R;
    int* resident_experts = expert_workspace;
    int* resident_counts = rank_workspace;
    repair_rank_loads(output.quota, expert_rank_masks, rank_expert_loads,
        rank_loads, resident_experts, resident_counts, max_rank_load,
        replica_fill, repair_rounds, source_order, order_workspace, geometry);
  }
  write_placement(output, expert_rank_masks, rank_loads, max_rank_load, source, geometry);
}

}  // namespace infiepflow::planner
