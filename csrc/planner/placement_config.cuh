#pragma once

#include <cuda_runtime.h>
#include <cstdint>
namespace infiepflow::planner {

// Candidate IDs are the stable score tie-break for the single-node catalog.
enum class CandidateKind {
  Balanced, Domain, BalancedDomain, FreeDomain, Demand,
  CapacityAffinity, MasterCoordinated, SeedCoordinated, AdaptiveDomain
};

constexpr int kBaseCandidateCount = static_cast<int>(CandidateKind::AdaptiveDomain);
constexpr int kMaxRanks = 8;
constexpr int kMaxExperts = 288;
constexpr int T = 256;

struct PlannerGeometry {
  int ranks;
  int experts;

  __host__ __device__ constexpr int masters_per_rank() const { return experts / ranks; }
  __host__ __device__ constexpr int slots_per_rank() const { return 2 * masters_per_rank(); }
  __host__ __device__ constexpr int domain_width() const { return ranks / 2; }
  __host__ __device__ constexpr int candidates() const { return kBaseCandidateCount + (ranks == 8); }
  // Loads, two reserved cross-node rows, then intra-node sends and receives.
  __host__ __device__ constexpr int local_send_offset() const { return 3 * ranks; }
  __host__ __device__ constexpr int local_receive_offset() const { return 4 * ranks; }
  __host__ __device__ constexpr int endpoint_fields() const { return 5 * ranks; }
  // Expert counts followed by pair counts (a < b).
  __host__ __device__ constexpr int pair_packet_size() const {
    return experts + experts * (experts - 1) / 2;
  }
  __host__ __device__ constexpr int control_threads() const {
    return experts <= T ? T : ((experts + 127) / 128) * 128;
  }
};

__device__ inline int pair_offset(int a, int b, int experts) {
  const int i = min(a, b), j = max(a, b);
  return experts + i * (2 * experts - i - 1) / 2 + j - i - 1;
}

}  // namespace infiepflow::planner
