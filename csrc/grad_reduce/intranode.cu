#include <climits>
#include <cstdint>
#include <utility>
#include <vector>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <nccl_device.h>
#include <torch/extension.h>

#include "../common/exception.cuh"

namespace infiepflow::grad_reduce {

constexpr int kBlocks = 8;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kTmaBanks = 2;
constexpr int kPanelElements = 16384;
constexpr int kTileElements = 2048;
constexpr int kTmaBytes = kWarps * kTmaBanks * kTileElements * sizeof(float);

struct GradPanel {
  int fc_index, slot_offset, elements;
};

struct ReplicaLocation {
  int rank, slot;
};

// One [masters_per_rank, fc1_elements + fc2_elements] FP32 window per EP rank.
// Panels stay within FC1 or FC2 so each panel has a single output pointer.
struct ReplicaGradLayout {
  int ranks, masters_per_rank;
  int fc1_elements, fc2_elements, elements_per_slot;
  int fc1_panels, panels_per_slot;

  __host__ __device__ int physical_slots() const { return 2 * ranks * masters_per_rank; }

  size_t shared_bytes() const {
    return kTmaBytes + (size_t(physical_slots()) + 2 * masters_per_rank) * sizeof(int) +
        size_t(ranks) * masters_per_rank * sizeof(ReplicaLocation);
  }

  __device__ GradPanel panel(int index) const {
    const int fc = index >= fc1_panels;
    const int offset = (index - (fc ? fc1_panels : 0)) * kPanelElements;
    const int remaining = (fc ? fc2_elements : fc1_elements) - offset;
    return {fc, offset + (fc ? fc1_elements : 0), min(remaining, kPanelElements)};
  }

  __device__ uint64_t offset_bytes(int slot, int element) const {
    return (uint64_t(slot) * elements_per_slot + element) * sizeof(float);
  }
};

__device__ __forceinline__ void init_tma_barrier(uint64_t* barrier) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::
               "r"(unsigned(__cvta_generic_to_shared(barrier))) : "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void tma_load(float* destination, const float* source,
                                        uint64_t* barrier, int bytes) {
  const unsigned handle = unsigned(__cvta_generic_to_shared(barrier));
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::
               "r"(handle), "r"(bytes) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
               " [%0], [%1], %2, [%3];" ::
               "r"(unsigned(__cvta_generic_to_shared(destination))), "l"(source),
               "r"(bytes), "r"(handle) : "memory");
}

__device__ __forceinline__ void tma_wait(uint64_t* barrier, unsigned phase) {
  asm volatile("{ .reg .pred done;"
               " again: mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;"
               " @!done bra again; }" ::
               "r"(unsigned(__cvta_generic_to_shared(barrier))), "r"(phase) : "memory");
}

__device__ __forceinline__ void sync_ep_block(ncclDevComm_t comm) {
  const ncclCoopCta coop{};
  ncclLsaBarrierSession<ncclCoopCta> barrier(coop, comm, ncclTeamTagLsa(), blockIdx.x);
  barrier.sync(coop, cuda::memory_order_acq_rel);
}

// reverse [2 * E] maps physical slots to logical experts. Each rank's masters
// precede its replica slots. master_grad_ptrs [masters_per_rank, 2]
// holds the FC1 and FC2 FP32 accumulation addresses of the local masters.
__global__ __launch_bounds__(kThreads, 1) void reduce_intranode(
    ncclDevComm_t comm, ncclWindow_t window, ReplicaGradLayout layout,
    const int* reverse, const int64_t* master_grad_ptrs) {
  const int thread = threadIdx.x, warp = thread / 32, lane = thread % 32;
  __shared__ int active_count;
  __shared__ __align__(8) uint64_t barriers[kWarps * kTmaBanks];
  extern __shared__ __align__(128) unsigned char storage[];
  auto* tiles = reinterpret_cast<float*>(storage);
  const int physical_slots = layout.physical_slots();
  const int masters_per_rank = layout.masters_per_rank;
  auto* slot_to_expert = reinterpret_cast<int*>(storage + kTmaBytes);
  int* replica_counts = slot_to_expert + physical_slots;
  int* active_masters = replica_counts + masters_per_rank;
  auto* replica_locations = reinterpret_cast<ReplicaLocation*>(active_masters + masters_per_rank);
  for (int slot = thread; slot < physical_slots; slot += kThreads) slot_to_expert[slot] = reverse[slot];
  if (thread < kWarps * kTmaBanks) init_tma_barrier(barriers + thread);
  __syncthreads();

  // Placement has at most one replica of each expert per rank. Keep the peer
  // rank and slot order fixed for FP32 accumulation.
  for (int master = thread; master < masters_per_rank; master += kThreads) {
    const int expert = comm.rank * masters_per_rank + master;
    ReplicaLocation* locations = replica_locations + master * layout.ranks;
    int count = 0;
    for (int peer = 0; peer < layout.ranks; ++peer)
      for (int slot = 0; slot < masters_per_rank; ++slot)
        if (slot_to_expert[(2 * peer + 1) * masters_per_rank + slot] == expert)
          locations[count++] = {peer, slot};
    replica_counts[master] = count;
  }
  __syncthreads();
  if (thread == 0) {
    int count = 0;
    for (int master = 0; master < masters_per_rank; ++master)
      if (replica_counts[master]) active_masters[count++] = master;
    active_count = count;
  }
  __syncthreads();
  sync_ep_block(comm);  // All ranks have published their replica gradients.

  float* banks = tiles + warp * kTmaBanks * kTileElements;
  uint64_t* bank_barriers = barriers + warp * kTmaBanks;
  unsigned phase[kTmaBanks] = {};
  constexpr int elements_per_lane = kTileElements / 32;
  // Consecutive warps process the same panel for different masters.
  for (int work = blockIdx.x * kWarps + warp; work < active_count * layout.panels_per_slot;
       work += kBlocks * kWarps) {
    const int master = active_masters[work % active_count];
    const GradPanel panel = layout.panel(work / active_count);
    const int replicas = replica_counts[master];
    const ReplicaLocation* locations = replica_locations + master * layout.ranks;
    const int transfers = ((panel.elements + kTileElements - 1) / kTileElements) * replicas;
    const auto load_tile = [&](int transfer) {
      const ReplicaLocation location = locations[transfer % replicas];
      const int offset = (transfer / replicas) * kTileElements;
      const int elements = min(kTileElements, panel.elements - offset);
      const auto* source = static_cast<const float*>(ncclGetLsaPointer(window,
          layout.offset_bytes(location.slot, panel.slot_offset + offset), location.rank));
      const int bank = transfer % kTmaBanks;
      // Order the acquired LSA writes before the async proxy reads them.
      asm volatile("fence.proxy.async.global;" ::: "memory");
      tma_load(banks + bank * kTileElements, source, bank_barriers + bank, elements * sizeof(float));
    };
    int submitted = 0;
    if (lane == 0) {
      while (submitted < min(transfers, kTmaBanks)) {
        load_tile(submitted);
        ++submitted;
      }
    }
    for (int offset = 0; offset < panel.elements; offset += kTileElements) {
      const int elements = min(kTileElements, panel.elements - offset);
      float sums[elements_per_lane];
#pragma unroll
      for (int i = 0; i < elements_per_lane; ++i) sums[i] = 0.f;
      for (int replica = 0; replica < replicas; ++replica) {
        const int transfer = (offset / kTileElements) * replicas + replica;
        const int bank = transfer % kTmaBanks;
        if (lane == 0) tma_wait(bank_barriers + bank, phase[bank]);
        __syncwarp();
#pragma unroll
        for (int i = 0; i < elements_per_lane; ++i) {
          const int column = (i / 4) * 128 + lane * 4 + i % 4;
          if (column < elements) sums[i] += banks[bank * kTileElements + column];
        }
        __syncwarp();  // All lanes have read the bank before the next load can reuse it.
        phase[bank] ^= 1;
        if (lane == 0) {
          const int limit = min(transfers, transfer + 1 + kTmaBanks);
          while (submitted < limit) {
            load_tile(submitted);
            ++submitted;
          }
        }
      }

      const int target_offset = panel.slot_offset + offset - (panel.fc_index ? layout.fc1_elements : 0);
      auto* target = reinterpret_cast<float4*>(
          reinterpret_cast<float*>(master_grad_ptrs[2 * master + panel.fc_index]) + target_offset);
      // Issue the master gradient loads together to overlap their latency.
      float4 master_values[elements_per_lane / 4];
#pragma unroll
      for (int i = 0; i < elements_per_lane / 4; ++i) {
        const int column = i * 128 + lane * 4;
        if (column < elements) master_values[i] = target[column / 4];
      }
#pragma unroll
      for (int i = 0; i < elements_per_lane / 4; ++i) {
        const int column = i * 128 + lane * 4;
        if (column < elements) {
          float4 value = master_values[i];
          value.x += sums[4 * i];
          value.y += sums[4 * i + 1];
          value.z += sums[4 * i + 2];
          value.w += sums[4 * i + 3];
          target[column / 4] = value;
        }
      }
    }
  }

  __syncthreads();
  sync_ep_block(comm);  // Retire peer reads before any rank rewrites the replica arena.
  if (thread < kWarps * kTmaBanks)
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];" ::
                 "r"(unsigned(__cvta_generic_to_shared(barriers + thread))) : "memory");
}

class GradReducer {
 public:
  GradReducer(uint64_t address, torch::Tensor prototype, int64_t fc1_elements)
      : comm_(reinterpret_cast<ncclComm_t>(address)) {
    INFIEPFLOW_HOST_ASSERT(
        prototype.is_cuda() && prototype.dim() == 2 && prototype.is_contiguous() &&
            (prototype.scalar_type() == torch::kFloat32 || prototype.scalar_type() == torch::kBFloat16) &&
            prototype.size(0) > 0 && fc1_elements > 0 && fc1_elements < prototype.size(1) &&
            fc1_elements % 4 == 0 && prototype.size(1) % 4 == 0 && prototype.size(1) < INT_MAX,
        "Gradient transport requires an aligned [E/EP, fc1+fc2] FP32/BF16 prototype");
    c10::cuda::CUDAGuard guard(prototype.device());

    ncclCommProperties_t properties = NCCL_COMM_PROPERTIES_INITIALIZER;
    NCCL_CHECK(ncclCommQueryProperties(comm_, &properties));
    const int ranks = properties.nRanks;
    const ncclTeam_t lsa = ncclTeamLsa(comm_);
    INFIEPFLOW_HOST_ASSERT((ranks == 2 || ranks == 4 || ranks == 8) && properties.deviceApiSupport &&
                            lsa.nRanks == ranks && lsa.rank == properties.rank,
                        "Gradient transport requires EP2, EP4, or EP8 in one NCCL LSA domain");
    gin_type_ = static_cast<int>(properties.ginType);

    const int64_t masters_per_rank = prototype.size(0);
    const int width = int(prototype.size(1));
    const int fc2_elements = width - int(fc1_elements);
    const int fc1_panels = 1 + (int(fc1_elements) - 1) / kPanelElements;
    const int panels_per_slot = fc1_panels + 1 + (fc2_elements - 1) / kPanelElements;
    INFIEPFLOW_HOST_ASSERT(masters_per_rank <= INT_MAX / (2 * ranks) &&
                            masters_per_rank <= (INT_MAX - kBlocks * kWarps) / panels_per_slot,
                        "Gradient layout exceeds the slot or panel index range");
    layout_ = {ranks, int(masters_per_rank), int(fc1_elements), fc2_elements, width,
               fc1_panels, panels_per_slot};

    cudaFuncAttributes attributes{};
    CUDA_CHECK(cudaFuncGetAttributes(&attributes, reduce_intranode));
    int max_shared = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                                      prototype.get_device()));
    shared_bytes_ = layout_.shared_bytes();
    INFIEPFLOW_HOST_ASSERT(attributes.sharedSizeBytes + shared_bytes_ <= size_t(max_shared),
                        "Gradient metadata and TMA banks exceed the shared-memory limit");
    // This per-device function attribute is shared by reducers with different geometries.
    CUDA_CHECK(cudaFuncSetAttribute(reduce_intranode, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    max_shared - int(attributes.sharedSizeBytes)));

    ncclDevCommRequirements_t requirements = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    requirements.lsaBarrierCount = kBlocks;
    NCCL_CHECK(ncclDevCommCreate(comm_, &requirements, &device_comm_));
    created_ = true;
    try {
      const size_t bytes = size_t(masters_per_rank) * width * sizeof(float);
      void* memory = nullptr;
      NCCL_CHECK(ncclMemAlloc(&memory, bytes));
      replica_grads_ = torch::from_blob(memory, {masters_per_rank, width},
          [](void* pointer) { ncclMemFree(pointer); }, prototype.options().dtype(torch::kFloat32));
      NCCL_CHECK(ncclCommWindowRegister(comm_, memory, bytes, &window_, NCCL_WIN_COLL_SYMMETRIC));
      CUDA_CHECK(cudaMemsetAsync(memory, 0, bytes, at::cuda::getCurrentCUDAStream()));
    } catch (...) {
      close();
      throw;
    }
  }

  ~GradReducer() { close(); }
  GradReducer(const GradReducer&) = delete;
  GradReducer& operator=(const GradReducer&) = delete;

  torch::Tensor replica_grads() const { return replica_grads_; }
  int gin_type() const { return gin_type_; }
  int64_t scratch_bytes() const { return 0; }

  int bind_master_grads(torch::Tensor pointers) {
    INFIEPFLOW_HOST_ASSERT(created_ && pointers.device() == replica_grads_.device() &&
                            pointers.scalar_type() == torch::kInt64 && pointers.is_contiguous() &&
                            pointers.numel() == 2 * layout_.masters_per_rank,
                        "Gradient reduction requires a CUDA int64 [E/EP, 2] pointer table");
    const int binding = int(master_grad_tables_.size());
    master_grad_tables_.push_back(std::move(pointers));
    return binding;
  }

  void run(torch::Tensor reverse, int binding) {
    INFIEPFLOW_HOST_ASSERT(created_ && binding >= 0 && size_t(binding) < master_grad_tables_.size(),
                        "Invalid master gradient binding");
    INFIEPFLOW_HOST_ASSERT(reverse.device() == replica_grads_.device() &&
                            reverse.scalar_type() == torch::kInt32 && reverse.is_contiguous() &&
                            reverse.numel() == layout_.physical_slots(),
                        "Gradient reduction requires a CUDA int32 [2*E] reverse map");
    c10::cuda::CUDAGuard guard(replica_grads_.device());
    reduce_intranode<<<kBlocks, kThreads, shared_bytes_, at::cuda::getCurrentCUDAStream()>>>(
        device_comm_, window_, layout_, reverse.data_ptr<int>(), master_grad_tables_[binding].data_ptr<int64_t>());
    CUDA_CHECK(cudaGetLastError());
  }

  void close() noexcept {
    if (window_) {
      ncclCommWindowDeregister(comm_, window_);
      window_ = nullptr;
    }
    if (created_) {
      ncclDevCommDestroy(comm_, &device_comm_);
      created_ = false;
    }
  }

 private:
  ncclComm_t comm_;
  ncclDevComm_t device_comm_{};
  ncclWindow_t window_ = nullptr;
  ReplicaGradLayout layout_{};
  size_t shared_bytes_ = 0;
  torch::Tensor replica_grads_;
  std::vector<torch::Tensor> master_grad_tables_;
  int gin_type_ = 0;
  bool created_ = false;
};

}  // namespace infiepflow::grad_reduce

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  using infiepflow::grad_reduce::GradReducer;
  pybind11::class_<GradReducer>(module, "GradReducer", pybind11::module_local())
      .def(pybind11::init<uint64_t, torch::Tensor, int64_t>())
      .def("replica_grads", &GradReducer::replica_grads)
      .def("bind_master_grads", &GradReducer::bind_master_grads)
      .def("run", &GradReducer::run)
      .def("scratch_bytes", &GradReducer::scratch_bytes)
      .def("gin_type", &GradReducer::gin_type)
      .def("close", &GradReducer::close);
}
