#pragma once

#include <cuda/atomic>
#include <nccl_device.h>
#include "schedule.cuh"

namespace infiepflow::overlap {
constexpr int kComponents = 2;
constexpr int kCopyWorkers = 8;
constexpr int kCopyThreads = 512;

struct WorkerConfig {
  int ranks, layers, masters, replicas, capacity, control_window;

  // Each FC has a separate row of source-ready, task-done, replica-ready and
  // outgoing-reader flags. Slots and tasks use the invocation generation.
  __host__ __device__ int task_flags() const { return ranks; }
  __host__ __device__ int replica_flags() const { return ranks + capacity; }
  __host__ __device__ int readers_flag() const { return replica_flags() + replicas; }
  __host__ __device__ int phase_words() const { return readers_flag() + 1; }

  __host__ __device__ std::uint64_t reader_epoch_end(std::uint64_t generation) const {
    // Leave room for every task to be an outgoing reader in the next epoch.
    return (generation + 1) * (capacity + 1);
  }
};

__device__ inline std::uint64_t read_flag(std::uint64_t* pointer) {
  return cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>(*pointer).load(cuda::memory_order_acquire);
}

__device__ inline void write_flag(std::uint64_t* pointer, std::uint64_t value) {
  cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>(*pointer).store(value, cuda::memory_order_release);
}

// EP ranks and LSA ranks have the same ordering.
__device__ inline std::uint64_t* peer_phase_flags(ncclWindow_t window,
    std::uint64_t* local, int rank, int peer, int phase_offset) {
  return peer == rank ? local : static_cast<std::uint64_t*>(
      ncclGetLsaPointer(window, phase_offset * sizeof(std::uint64_t), peer));
}

__global__ void publish_copy_phase(ncclDevComm_t comm, ncclWindow_t window, std::uint64_t* flags,
    int* task_claims, const CopyTask* tasks, const int* control, WorkerConfig config,
    int component, std::uint64_t generation, bool wait_for_peers) {
  // Every rank must finish its previous invocation before task rows are reused.
  if (wait_for_peers) {
    const ncclCoopCta coop{};
    ncclLsaBarrierSession<ncclCoopCta> barrier(coop, comm, ncclTeamTagLsa(), 0);
    barrier.sync(coop, cuda::memory_order_acq_rel);
  }
  const int rank = comm.rank, count = control[0];
  if (control[2] || count < 0 || count > config.capacity) { asm volatile("trap;"); return; }
  extern __shared__ int active_slots[];
  __shared__ int outgoing_readers;
  __shared__ unsigned destinations;
  const auto local_bit = std::uint32_t{1} << rank;
  for (int slot = threadIdx.x; slot < config.replicas; slot += blockDim.x) active_slots[slot] = 0;
  if (threadIdx.x == 0) {
    outgoing_readers = 0;
    destinations = local_bit;
  }
  __syncthreads();
  for (int i = threadIdx.x; i < count; i += blockDim.x) {
    task_claims[i] = 0;
    const CopyTask task = tasks[i];
    if (!(task.notify_ranks & local_bit)) write_flag(flags + config.task_flags() + i, generation);
    if (task.source_rank == rank) {
      atomicAdd(&outgoing_readers, 1);
      atomicOr(&destinations, std::uint32_t{1} << task.destination_rank);
    }
    if (task.destination_rank == rank)
      active_slots[task.replica_slot] = 1;  // Each destination slot generates at most one task.
  }
  __syncthreads();
  for (int slot = threadIdx.x; slot < config.replicas; slot += blockDim.x)
    if (!active_slots[slot]) write_flag(flags + config.replica_flags() + slot, generation);
  if (threadIdx.x == 0) {
    // Each completed destination read advances this counter by one.
    write_flag(flags + config.readers_flag(), config.reader_epoch_end(generation) - outgoing_readers);
    __threadfence_system();
  }
  __syncthreads();
  const int phase_offset = component * config.phase_words();
  for (int peer = threadIdx.x; peer < config.ranks; peer += blockDim.x)
    if (destinations & (std::uint32_t{1} << peer))
      write_flag(peer_phase_flags(window, flags, rank, peer, phase_offset) + rank, generation);
}
}  // namespace infiepflow::overlap
