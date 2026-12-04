#pragma once

#include <cstdint>

namespace infiepflow::overlap {
constexpr int kMaxRanks = 32;
constexpr int kMaxExperts = 1 << 14;
constexpr int kMaxReplicaSlotsPerRank = 256;
constexpr int kMaxWeightJobs = 512;
constexpr int kCreditsPerRank = 4;

// Indices refer to earlier rows in the final task order. notify_ranks includes
// the master, replica destination and ranks waiting on this task's completion.
struct CopyTask {
  int source_rank, destination_rank, expert, replica_slot;
  int send_predecessor, recv_predecessor;
  std::uint32_t notify_ranks;
};
constexpr int kTaskColumns = 7;
static_assert(sizeof(CopyTask) == kTaskColumns * sizeof(int));
}  // namespace infiepflow::overlap
