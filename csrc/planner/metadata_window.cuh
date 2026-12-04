#pragma once

// Single-node metadata uses NCCL LSA. The inter-node design uses ncclGin::get().
#include <nccl.h>
#include <nccl_device.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstddef>
#include "../common/exception.cuh"
#include "placement_config.cuh"

namespace infiepflow::planner {

// Device view of the registered window and its LSA communicator.
struct WindowView {
  ncclDevComm_t comm;
  ncclWindow_t window;

  __device__ int* local_row(size_t byte_offset = 0) const {
    return static_cast<int*>(ncclGetLocalPointer(window, byte_offset));
  }
  __device__ const int* row(int source, size_t byte_offset = 0) const {
    return static_cast<const int*>(ncclGetLsaPointer(window, byte_offset, source));
  }
};

// Owns one device communicator and one registered window per planner.
// The window starts with shared scratch, followed by two routing-statistics packets.
class MetadataWindow {
 public:
  MetadataWindow(ncclComm_t comm, int rank, int device, int scratch_ints, PlannerGeometry geometry)
      : comm_(comm), rank_info_offset_(size_t((scratch_ints + 3) / 4) * sizeof(int4)) {
    INFIEPFLOW_HOST_ASSERT(comm_ && rank >= 0 && rank < geometry.ranks && device >= 0,
        "Invalid planner communicator, rank, or device");
    c10::cuda::CUDAGuard guard(c10::Device(c10::kCUDA, device));
    int parent_device = -1;
    NCCL_CHECK(ncclCommCuDevice(comm_, &parent_device));
    INFIEPFLOW_HOST_ASSERT(parent_device == device, "Planner communicator CUDA device mismatch");

    int version = 0;
    NCCL_CHECK(ncclGetVersion(&version));
    INFIEPFLOW_HOST_ASSERT(version == NCCL_VERSION_CODE, "Planner compile/runtime NCCL mismatch");
    ncclCommProperties_t properties = NCCL_COMM_PROPERTIES_INITIALIZER;
    NCCL_CHECK(ncclCommQueryProperties(comm_, &properties));
    INFIEPFLOW_HOST_ASSERT(properties.nRanks == geometry.ranks && properties.rank == rank &&
        properties.deviceApiSupport, "Planner requires a matching device communicator");

    const ncclTeam_t lsa = ncclTeamLsa(comm_);
    INFIEPFLOW_HOST_ASSERT(lsa.nRanks == geometry.ranks && lsa.rank == rank,
        "Planner requires all EP ranks in one NVLink LSA team");
    ncclDevCommRequirements_t requirements = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    requirements.lsaBarrierCount = 1;
    requirements.ginContextCount = 0;
    NCCL_CHECK(ncclDevCommCreate(comm_, &requirements, &device_comm_));

    try {
      const size_t window_bytes = rank_info_offset_ + 2 * geometry.pair_packet_size() * sizeof(int);
      NCCL_CHECK(ncclMemAlloc(&memory_, window_bytes));
      NCCL_CHECK(ncclCommWindowRegister(comm_, memory_, window_bytes, &window_,
                                       NCCL_WIN_COLL_SYMMETRIC));
    } catch (...) {
      close();
      throw;
    }
  }

  MetadataWindow(const MetadataWindow&) = delete;
  MetadataWindow& operator=(const MetadataWindow&) = delete;
  ~MetadataWindow() { close(); }

  WindowView view() const {
    return {device_comm_, window_};
  }

  size_t rank_info_offset() const { return rank_info_offset_; }

 private:
  void close() noexcept {
    if (window_) ncclCommWindowDeregister(comm_, window_);
    if (memory_) ncclMemFree(memory_);
    ncclDevCommDestroy(comm_, &device_comm_);
  }

  // PyTorch owns the host communicator.
  ncclComm_t comm_;
  size_t rank_info_offset_;
  ncclDevComm_t device_comm_{};
  ncclWindow_t window_ = nullptr;
  void* memory_ = nullptr;
};
}  // namespace infiepflow::planner
