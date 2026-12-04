#pragma once

#include "worker_protocol.cuh"

namespace infiepflow::overlap {
constexpr int kWeightBulkBytes = 12 * 1024;
constexpr int kTmaStorage = kCopyThreads / 32 * (kWeightBulkBytes + sizeof(std::uint64_t));

constexpr int copy_shared_bytes(int capacity) {
  return kTmaStorage + capacity * (sizeof(CopyTask) + sizeof(int));
}

// Complete 16-byte units belong to fixed warp strides; caller handles byte tails.
__device__ inline int bulk_copy_tile(std::int64_t bytes, int warp, int warps,
                                     int tile_index, std::int64_t& offset) {
  offset = (static_cast<std::int64_t>(tile_index) * warps + warp) * kWeightBulkBytes;
  const auto remaining = bytes / 16 * 16 - offset;
  return remaining <= 0 ? 0 : remaining < kWeightBulkBytes ? static_cast<int>(remaining) : kWeightBulkBytes;
}

// An elected lane stages each tile in shared memory before copying it to the destination.
__device__ inline void weight_bulk_copy(const char* input, char* output, int bytes,
                                        char* buffer, std::uint64_t* barrier, int& phase) {
#if __CUDA_ARCH__ >= 900
  const auto smem = static_cast<unsigned>(__cvta_generic_to_shared(buffer));
  const auto bar = static_cast<unsigned>(__cvta_generic_to_shared(barrier));
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(smem), "l"(input), "r"(bytes), "r"(bar) : "memory");
  asm volatile("{ .reg .pred done; wait_loop: mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1; "
               "@!done bra wait_loop; }" :: "r"(bar), "r"(phase) : "memory");
  phase ^= 1;
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
               :: "l"(output), "r"(smem), "r"(bytes) : "memory");
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
  // Release the shared source for the next tile. Destination completion is
  // explicitly drained separately before this expert can publish readiness.
  asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
#else
  asm volatile("trap;");
#endif
}

// A worker claims one ready task and copies its entire FC weight.
__global__ void copy_replica_weights(ncclDevComm_t comm, const std::uint64_t* windows,
    const std::uint64_t* addresses, const std::int64_t* master_ranges, const std::int64_t* replica_ranges,
    std::uint64_t* flags, int* task_claims, const CopyTask* tasks, const int* control, const int* owners,
    WorkerConfig config, int layer, int component, std::uint64_t generation) {
  const int rank = comm.rank, count = control[0];
  if (count == 0) return;
  __shared__ int local_count, selected;
  __shared__ int source_rank, source_window, destination_window;
  __shared__ std::int64_t source_offset, destination_offset, bytes;
  extern __shared__ __align__(128) unsigned char bulk_storage[];
  auto* cached_tasks = reinterpret_cast<CopyTask*>(bulk_storage + kTmaStorage);
  auto* local_tasks = reinterpret_cast<int*>(cached_tasks + config.capacity);
  constexpr int warps = kCopyThreads / 32;
  const int warp = threadIdx.x / 32;
  auto* buffer = reinterpret_cast<char*>(bulk_storage) + warp * kWeightBulkBytes;
  auto* barrier = reinterpret_cast<std::uint64_t*>(bulk_storage + warps * kWeightBulkBytes) + warp;
  int phase = 0;
#if __CUDA_ARCH__ >= 900
  if (threadIdx.x % 32 == 0) {
    const auto bar = static_cast<unsigned>(__cvta_generic_to_shared(barrier));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
#else
  asm volatile("trap;"); return;
#endif
  for (int i = threadIdx.x; i < count; i += blockDim.x) cached_tasks[i] = tasks[i];
  __syncthreads();
  if (threadIdx.x == 0) {
    local_count = 0;
    for (int i = 0; i < count; ++i)
      if (cached_tasks[i].destination_rank == rank) local_tasks[local_count++] = i;
  }
  __syncthreads();

  for (;;) {
    if (threadIdx.x == 0) {
      selected = -1;
      bool pending = false;
      for (int position = 0; position < local_count; ++position) {
        const int index = local_tasks[position];
        auto* done = flags + config.task_flags();
        auto finished = cuda::atomic_ref<std::uint64_t, cuda::thread_scope_device>(done[index]);
        if (finished.load(cuda::memory_order_relaxed) >= generation) continue;
        pending = true;
        auto claim = cuda::atomic_ref<int, cuda::thread_scope_device>(task_claims[index]);
        if (claim.load(cuda::memory_order_relaxed)) continue;
        const CopyTask task = cached_tasks[index];
        if (read_flag(flags + task.source_rank) < generation ||
            (task.send_predecessor >= 0 && read_flag(done + task.send_predecessor) < generation) ||
            (task.recv_predecessor >= 0 && read_flag(done + task.recv_predecessor) < generation)) continue;
        int unclaimed = 0;
        if (claim.compare_exchange_strong(unclaimed, 1, cuda::memory_order_relaxed)) {
          selected = index;
          break;
        }
      }
      if (!pending) selected = -2;
    }
    __syncthreads();
    if (selected == -2) return;
    if (selected == -1) { __nanosleep(256); __syncthreads(); continue; }

    if (threadIdx.x == 0) {
      const CopyTask task = cached_tasks[selected];
      const int master_slot = owners[2 * task.expert + 1];
      const auto* origin = master_ranges +
          (((task.source_rank * config.layers + layer) * config.masters + master_slot) * kComponents + component) * 3;
      const auto* target = replica_ranges + (task.replica_slot * kComponents + component) * 3;
      source_rank = task.source_rank;
      source_window = origin[0];
      source_offset = origin[1];
      destination_window = target[0];
      destination_offset = target[1];
      bytes = target[2];
    }
    __syncthreads();
    const auto window = reinterpret_cast<ncclWindow_t>(windows[source_window]);
    const auto* input = source_rank == rank
        ? reinterpret_cast<const char*>(addresses[source_window]) + source_offset
        : static_cast<const char*>(ncclGetLsaPointer(window, source_offset, source_rank));
    auto* output = reinterpret_cast<char*>(addresses[destination_window]) + destination_offset;
    const bool aligned = ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(output)) & 15) == 0;
    if (aligned && threadIdx.x % 32 == 0) {
#if __CUDA_ARCH__ >= 900
      asm volatile("fence.proxy.async.global;" ::: "memory");
#endif
      for (int tile_index = 0;; ++tile_index) {
        std::int64_t offset;
        const int tile_bytes = bulk_copy_tile(bytes, warp, warps, tile_index, offset);
        if (!tile_bytes) break;
        weight_bulk_copy(input + offset, output + offset, tile_bytes, buffer, barrier, phase);
      }
#if __CUDA_ARCH__ >= 900
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
      asm volatile("fence.proxy.async.global;" ::: "memory");
#endif
    }
    const int64_t tail = aligned ? bytes / 16 * 16 : 0;
    for (std::int64_t i = tail + threadIdx.x; i < bytes; i += blockDim.x) output[i] = input[i];
    __threadfence_system();
    __syncthreads();

    if (threadIdx.x == 0) {
      const CopyTask task = cached_tasks[selected];
      write_flag(flags + config.replica_flags() + task.replica_slot, generation);
      const auto control_window = reinterpret_cast<ncclWindow_t>(windows[config.control_window]);
      for (int peer = 0; peer < config.ranks; ++peer) {
        if (!(task.notify_ranks & (std::uint32_t{1} << peer))) continue;
        auto* peer_row = peer_phase_flags(control_window, flags, rank, peer, component * config.phase_words());
        write_flag(peer_row + config.task_flags() + selected, generation);
        if (peer == task.source_rank)
          cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>(peer_row[config.readers_flag()]).fetch_add(
              1, cuda::memory_order_release);
      }
    }
    __syncthreads();
  }
}
}  // namespace infiepflow::overlap
