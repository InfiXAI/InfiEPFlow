// Registered final storage and component lifetime management for expert copy.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <nccl.h>
#include <nccl_device.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <set>
#include <utility>
#include <vector>
#include "expert_copy.cuh"

namespace infiepflow::overlap {
void check_nccl(ncclResult_t result, const char* operation) {
  TORCH_CHECK(result == ncclSuccess, operation, ": ", ncclGetErrorString(result));
}

torch::Tensor allocate_bytes(int64_t bytes, int device) {
  TORCH_CHECK(bytes > 0 && device >= 0, "Allocation bytes/device must be positive/valid");
  c10::cuda::CUDAGuard guard(device);
  void* pointer = nullptr;
  check_nccl(ncclMemAlloc(&pointer, static_cast<size_t>(bytes)), "ncclMemAlloc final storage");
  // Tensor Storage owns allocation, so unregistering a window cannot invalidate
  // live Parameter/replica views. All aliases share this same deleter.
  return torch::from_blob(pointer, {bytes}, [device](void* address) {
    c10::cuda::CUDAGuard owner_guard(device);
    const auto result = ncclMemFree(address);
    if (result != ncclSuccess) TORCH_WARN("ncclMemFree final storage: ", ncclGetErrorString(result));
  }, torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, device));
}

std::vector<int64_t> gather_setup_metadata(const std::vector<int64_t>& values,
                                          ncclComm_t comm, int ranks, int device) {
  auto cpu_options = torch::TensorOptions().dtype(torch::kInt64);
  auto gpu_options = cpu_options.device(torch::kCUDA, device);
  auto local = torch::from_blob(const_cast<int64_t*>(values.data()),
      {static_cast<int64_t>(values.size())}, cpu_options).clone().to(gpu_options);
  auto gathered = torch::empty({ranks * static_cast<int64_t>(values.size())}, gpu_options);
  const auto stream = at::cuda::getCurrentCUDAStream();
  check_nccl(ncclAllGather(local.data_ptr<int64_t>(), gathered.data_ptr<int64_t>(),
                           values.size(), ncclInt64, comm, stream), "gather final-window metadata");
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  auto host = gathered.cpu();
  return std::vector<int64_t>(host.data_ptr<int64_t>(), host.data_ptr<int64_t>() + host.numel());
}

class ExpertWeightRuntime;

class DirectWeightWindows {
 public:
  DirectWeightWindows(uint64_t comm_pointer, std::vector<torch::Tensor> storage)
      : comm_(reinterpret_cast<ncclComm_t>(comm_pointer)), storage_(std::move(storage)) {
    TORCH_CHECK(comm_, "NCCL communicator required");
    check_nccl(ncclCommCuDevice(comm_, &device_), "ncclCommCuDevice");
    c10::cuda::CUDAGuard guard(device_);
    int version = 0;
    check_nccl(ncclGetVersion(&version), "ncclGetVersion");
    TORCH_CHECK(version == NCCL_VERSION_CODE, "NCCL compile/runtime versions differ");
    ncclCommProperties_t properties = NCCL_COMM_PROPERTIES_INITIALIZER;
    check_nccl(ncclCommQueryProperties(comm_, &properties), "ncclCommQueryProperties");
    TORCH_CHECK(properties.nRanks >= 1 && properties.nRanks <= kMaxRanks && properties.deviceApiSupport,
                "Direct storage requires NCCL Device API and EP<=32");
    const auto lsa = ncclTeamLsa(comm_);
    TORCH_CHECK(lsa.nRanks == properties.nRanks && lsa.rank == properties.rank,
                "Weight overlap requires the full EP group in one NCCL LSA team");
    // Validate collectively before any window registration. NCCL symmetric
    // registration alone permits unequal user lengths, so a local byte bound
    // cannot otherwise prove the peer window bound. An invalid rank must also
    // report its error before other ranks enter a mismatched registration loop.
    bool valid = !storage_.empty() && storage_.size() <= 65536;
    std::set<uint64_t> unique_addresses;
    for (const auto& tensor : storage_) {
      const bool good = tensor.is_cuda() && tensor.get_device() == device_ &&
          tensor.scalar_type() == torch::kUInt8 && tensor.is_contiguous() &&
          tensor.numel() > 0 && tensor.storage_offset() == 0 &&
          tensor.storage().nbytes() == static_cast<size_t>(tensor.numel());
      valid &= good;
      if (good) valid &= unique_addresses.insert(reinterpret_cast<uint64_t>(tensor.data_ptr())).second;
    }
    const auto schemas = gather_setup_metadata(
        {valid ? 1 : 0, static_cast<int64_t>(storage_.size())}, comm_, properties.nRanks, device_);
    for (int rank = 0; rank < properties.nRanks; ++rank)
      valid &= schemas[2 * rank] == 1 && schemas[2 * rank + 1] == static_cast<int64_t>(storage_.size());
    TORCH_CHECK(valid, "Final byte-window schemas/counts differ or are invalid across EP ranks");
    std::vector<int64_t> local_sizes;
    for (const auto& tensor : storage_) local_sizes.push_back(tensor.numel());
    const auto lengths = gather_setup_metadata(local_sizes, comm_, properties.nRanks, device_);
    for (int rank = 0; rank < properties.nRanks; ++rank)
      for (size_t window = 0; window < storage_.size(); ++window)
        valid &= lengths[rank * storage_.size() + window] == local_sizes[window];
    TORCH_CHECK(valid, "Final byte-window sizes differ across EP ranks");
    try {
      ncclDevCommRequirements_t requirements = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
      requirements.lsaBarrierCount = 1;
      requirements.ginContextCount = 0;
      check_nccl(ncclDevCommCreate(comm_, &requirements, &device_comm_), "ncclDevCommCreate direct");
      has_device_comm_ = true;
      std::vector<uint64_t> windows, addresses;
      for (const auto& tensor : storage_) {
        ncclWindow_t window = nullptr;
        check_nccl(ncclCommWindowRegister(comm_, tensor.data_ptr(), tensor.numel(), &window,
                                          NCCL_WIN_COLL_SYMMETRIC), "register final operand window");
        windows_.push_back(window);
        windows.push_back(reinterpret_cast<uint64_t>(window));
        addresses.push_back(reinterpret_cast<uint64_t>(tensor.data_ptr()));
      }
      // Keep the registered window handles and local addresses on the device.
      auto options = torch::TensorOptions().dtype(torch::kInt64);
      auto gpu = torch::Device(torch::kCUDA, device_);
      device_windows_ = torch::from_blob(windows.data(), {static_cast<int64_t>(windows.size())}, options).clone().to(gpu);
      device_addresses_ = torch::from_blob(addresses.data(), {static_cast<int64_t>(addresses.size())}, options).clone().to(gpu);
      C10_CUDA_CHECK(cudaEventCreateWithFlags(&finished_, cudaEventDisableTiming));
      C10_CUDA_CHECK(cudaEventRecord(finished_, at::cuda::getCurrentCUDAStream()));
    } catch (...) { close(); throw; }
  }

  ~DirectWeightWindows() {
    try { close(); } catch (const std::exception& error) { TORCH_WARN(error.what()); }
  }
  DirectWeightWindows(const DirectWeightWindows&) = delete;
  DirectWeightWindows& operator=(const DirectWeightWindows&) = delete;

  void close() {
    if (closed_) return;
    c10::cuda::CUDAGuard guard(device_);
    if (finished_) C10_CUDA_CHECK(cudaEventSynchronize(finished_));
    for (auto window : windows_)
      check_nccl(ncclCommWindowDeregister(comm_, window), "deregister final operand window");
    windows_.clear();
    if (has_device_comm_) {
      check_nccl(ncclDevCommDestroy(comm_, &device_comm_), "ncclDevCommDestroy direct");
      has_device_comm_ = false;
    }
    if (finished_) { C10_CUDA_CHECK(cudaEventDestroy(finished_)); finished_ = nullptr; }
    storage_.clear();
    closed_ = true;
  }

 private:
  friend class ExpertWeightRuntime;
  ncclComm_t comm_{};
  ncclDevComm_t device_comm_{};
  bool has_device_comm_ = false, closed_ = false;
  int device_ = 0;
  cudaEvent_t finished_{};
  std::vector<torch::Tensor> storage_;
  std::vector<ncclWindow_t> windows_;
  torch::Tensor device_windows_, device_addresses_;
};

class ExpertWeightRuntime {
  using WaitValue = CUresult (CUDAAPI*)(CUstream, CUdeviceptr, cuuint64_t, unsigned int);

 public:
  ExpertWeightRuntime(uint64_t comm_pointer, std::vector<torch::Tensor> storage,
                      torch::Tensor masters, torch::Tensor replicas)
      : master_ranges_(std::move(masters)), replica_ranges_(std::move(replicas)) {
    const auto comm = reinterpret_cast<ncclComm_t>(comm_pointer);
    TORCH_CHECK(comm, "Expert runtime communicator required");
    check_nccl(ncclCommCuDevice(comm, &device_), "ncclCommCuDevice workers");
    const c10::cuda::CUDAGuard guard(device_);
    ncclCommProperties_t properties = NCCL_COMM_PROPERTIES_INITIALIZER;
    check_nccl(ncclCommQueryProperties(comm, &properties), "query expert runtime properties");
    const int ranks = properties.nRanks, user_windows = static_cast<int>(storage.size());
    bool valid = ranks > 0 && ranks <= kMaxRanks && user_windows > 0;
    for (const auto& tensor : {master_ranges_, replica_ranges_})
      valid &= tensor.is_cuda() && tensor.get_device() == device_ &&
          tensor.scalar_type() == torch::kInt64 && tensor.is_contiguous();
    valid &= master_ranges_.dim() == 5 && replica_ranges_.dim() == 3;
    int layers = 0, masters_per_rank = 0, slots = 0;
    if (valid) {
      layers = master_ranges_.size(1);
      masters_per_rank = master_ranges_.size(2);
      slots = replica_ranges_.size(0);
      valid &= master_ranges_.size(0) == ranks && master_ranges_.size(4) == 3 &&
          master_ranges_.size(3) == kComponents &&
          replica_ranges_.size(1) == kComponents && replica_ranges_.size(2) == 3 &&
          layers > 0 && layers <= 4096 && masters_per_rank > 0 && masters_per_rank <= kMaxExperts / ranks &&
          slots >= 0 && slots <= masters_per_rank && slots <= kMaxReplicaSlotsPerRank && slots <= kMaxWeightJobs / ranks;
    }
    uint64_t hash = 1469598103934665603ull;
    if (valid) {
      auto origin = master_ranges_.cpu(), target = replica_ranges_.cpu();
      const auto* input = origin.data_ptr<int64_t>();
      const auto* output = target.data_ptr<int64_t>();
      auto check_range = [&](const int64_t* range, int component) {
        const auto window = range[0], offset = range[1], bytes = range[2];
        return window >= 0 && window < user_windows && offset >= 0 && bytes > 0 &&
            offset <= storage[window].numel() && bytes <= storage[window].numel() - offset &&
            bytes == input[3 * component + 2];
      };
      for (int64_t index = 0; index < origin.numel() / 3; ++index)
        valid &= check_range(input + index * 3, index % kComponents);
      for (int64_t index = 0; index < target.numel() / 3; ++index)
        valid &= check_range(output + index * 3, index % kComponents);
      if (valid) {
        auto overlap = [](const int64_t* first, const int64_t* second) {
          return first[0] == second[0] && first[1] < second[1] + second[2] &&
              second[1] < first[1] + first[2];
        };
        const auto local_origin = input + static_cast<int64_t>(properties.rank) * layers * masters_per_rank * kComponents * 3;
        for (int64_t index = 0; index < target.numel() / 3; ++index) {
          for (int64_t previous = 0; previous < index; ++previous)
            valid &= !overlap(output + index * 3, output + previous * 3);
          for (int64_t source = 0; source < static_cast<int64_t>(layers) * masters_per_rank * kComponents; ++source)
            valid &= !overlap(output + index * 3, local_origin + source * 3);
        }
      }
      for (int64_t index = 0; index < origin.numel(); ++index) { hash ^= input[index]; hash *= 1099511628211ull; }
      for (int64_t index = 0; index < target.numel(); ++index) { hash ^= output[index]; hash *= 1099511628211ull; }
    }
    cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
#if CUDART_VERSION >= 13000
    const auto driver_result = cudaGetDriverEntryPointByVersion("cuStreamWaitValue64",
        reinterpret_cast<void**>(&wait_value_), 11070, cudaEnableDefault, &status);
#else
    const auto driver_result = cudaGetDriverEntryPoint("cuStreamWaitValue64",
        reinterpret_cast<void**>(&wait_value_), cudaEnableDefault, &status);
#endif
    valid &= driver_result == cudaSuccess && status == cudaDriverEntryPointSuccess && wait_value_;
    const std::vector<int64_t> schema = {valid ? 1 : 0,
        layers, masters_per_rank, slots, user_windows, static_cast<int64_t>(hash)};
    const auto all = gather_setup_metadata(schema, comm, ranks, device_);
    for (int rank = 0; rank < ranks; ++rank)
      for (size_t column = 0; column < schema.size(); ++column)
        valid &= all[rank * schema.size() + column] == schema[column];
    TORCH_CHECK(valid, "Expert runtime metadata/config or stream-wait support differs/is invalid across EP");
    config_ = {ranks, layers, masters_per_rank, slots, ranks * slots, user_windows};
    control_bytes_ = allocate_bytes(kComponents * config_.phase_words() * sizeof(uint64_t), device_);
    control_bytes_.zero_();
    storage.push_back(control_bytes_);
    registered_ = std::make_unique<DirectWeightWindows>(comm_pointer, std::move(storage));
    try {
      auto options = torch::TensorOptions().device(torch::kCUDA, device_).dtype(torch::kInt32);
      task_claims_ = torch::empty({kComponents, config_.capacity}, options);
      // The allocator may retain this stream after the runtime closes.
      copy_stream_ = at::cuda::getStreamFromPool(true, device_);
      C10_CUDA_CHECK(cudaStreamCreateWithFlags(&reader_stream_, cudaStreamNonBlocking));
      for (auto* event : {&input_ready_, &arena_released_, &copy_complete_, &readers_complete_})
        C10_CUDA_CHECK(cudaEventCreateWithFlags(event, cudaEventDisableTiming));
      C10_CUDA_CHECK(cudaEventRecord(arena_released_, at::cuda::getCurrentCUDAStream()));
      for (int component = 0; component < kComponents; ++component) {
        const int offset = component * config_.phase_words() + config_.replica_flags();
        ready_flags_[component] = control_bytes_.narrow(0, offset * 8, slots * 8).view(torch::kInt64);
      }
      configure_workers();
    } catch (...) { close(); throw; }
  }

  ~ExpertWeightRuntime() {
    try { close(); } catch (const std::exception& error) { TORCH_WARN(error.what()); }
  }

  void begin(int layer, torch::Tensor tasks, torch::Tensor control,
             torch::Tensor owners, uint64_t schedule_ready, bool after_dispatch, bool backward) {
    TORCH_CHECK(!closed_ && submitted_components_ == 0 && layer >= 0 && layer < config_.layers &&
                schedule_ready && generation_ < (uint64_t{1} << 40) - 1,
                "Invalid weight copy invocation");
    for (const auto& tensor : {tasks, control, owners})
      TORCH_CHECK(tensor.is_cuda() && tensor.get_device() == device_ && tensor.is_contiguous() &&
                  tensor.scalar_type() == torch::kInt32, "Copy schedule must be contiguous CUDA int32");
    TORCH_CHECK(tasks.dim() == 2 && tasks.size(0) == config_.capacity && tasks.size(1) == kTaskColumns &&
                control.numel() == 3 && owners.dim() == 2 &&
                owners.size(0) == config_.ranks * config_.masters && owners.size(1) == 2,
                "Invalid copy schedule shape");

    const c10::cuda::CUDAGuard guard(device_);
    const auto caller = at::cuda::getCurrentCUDAStream();
    cudaStreamCaptureStatus capture;
    C10_CUDA_CHECK(cudaStreamIsCapturing(caller, &capture));
    TORCH_CHECK(capture == cudaStreamCaptureStatusNone, "Weight copy requires uncaptured submission");

    layer_ = layer;
    ++generation_;
    tasks_ = std::move(tasks);
    control_ = std::move(control);
    owners_ = std::move(owners);
    const auto storage_stream = c10::cuda::getStreamFromExternal(copy_stream_, device_);
    for (const auto& tensor : {tasks_, control_, owners_})
      c10::cuda::CUDACachingAllocator::recordStream(tensor.storage().data_ptr(), storage_stream);

    C10_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, arena_released_, 0));
    C10_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, reinterpret_cast<cudaEvent_t>(
        static_cast<uintptr_t>(schedule_ready)), 0));
    submit_component(backward ? 1 : 0, caller, !after_dispatch);
    if (backward) submit_component(0, caller);
  }

  void start_fc2() {
    TORCH_CHECK(!closed_ && submitted_components_ == 1, "FC2 copy requires a live FC1 copy");
    const c10::cuda::CUDAGuard guard(device_);
    submit_component(1, at::cuda::getCurrentCUDAStream());
  }

  std::pair<torch::Tensor, uint64_t> ready_signal(int component) const {
    TORCH_CHECK(!closed_ && component >= 0 && component < submitted_components_,
                "Replica-ready flags require a submitted component");
    return {ready_flags_[component], generation_};
  }

  void finish() {
    TORCH_CHECK(!closed_ && submitted_components_ > 0, "Weight copy has no active invocation");
    if (submitted_components_ == 1) start_fc2();
    const c10::cuda::CUDAGuard guard(device_);
    const auto caller = at::cuda::getCurrentCUDAStream();
    C10_CUDA_CHECK(cudaEventRecord(readers_complete_, reader_stream_));
    C10_CUDA_CHECK(cudaStreamWaitEvent(caller, copy_complete_, 0));
    C10_CUDA_CHECK(cudaStreamWaitEvent(caller, readers_complete_, 0));
    C10_CUDA_CHECK(cudaEventRecord(arena_released_, caller));
    submitted_components_ = 0;
  }

  void wait_sources() {
    TORCH_CHECK(!closed_ && submitted_components_ == 0, "Master weights have an active replica copy");
    if (generation_) {
      const c10::cuda::CUDAGuard guard(device_);
      C10_CUDA_CHECK(cudaStreamWaitEvent(at::cuda::getCurrentCUDAStream(), readers_complete_, 0));
    }
  }

  std::vector<int64_t> topology() const {
    TORCH_CHECK(!closed_, "Topology requires a live weight runtime");
    const auto& comm = registered_->device_comm_;
    return {comm.nRanks, comm.lsaRank, comm.lsaSize, comm.ginContextCount, kCopyWorkers, kCopyThreads};
  }

  void close() {
    if (closed_) return;
    const c10::cuda::CUDAGuard guard(device_);
    if (submitted_components_) finish();
    if (copy_stream_) C10_CUDA_CHECK(cudaDeviceSynchronize());
    for (auto* event : {&arena_released_, &input_ready_, &copy_complete_, &readers_complete_})
      if (*event) {
        C10_CUDA_CHECK(cudaEventDestroy(*event));
        *event = nullptr;
      }
    if (reader_stream_) {
      C10_CUDA_CHECK(cudaStreamDestroy(reader_stream_));
      reader_stream_ = nullptr;
    }
    if (registered_) registered_->close();
    closed_ = true;
  }

 private:
  void configure_workers() {
    const auto kernel = reinterpret_cast<const void*>(copy_replica_weights);
    cudaFuncAttributes attributes{};
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));
    int major = 0, limit = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device_));
    const int available = limit - static_cast<int>(attributes.sharedSizeBytes);
    const int bytes = copy_shared_bytes(config_.capacity);
    TORCH_CHECK(major >= 9 && bytes <= available,
                "Weight copy requires a Hopper TMA shared-memory block");
    // All runtime instances on this device share the kernel's dynamic memory ceiling.
    const int ceiling = std::min(available, copy_shared_bytes(kMaxWeightJobs));
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, ceiling));
    int active = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active, kernel, kCopyThreads, bytes));
    TORCH_CHECK(active > 0, "Weight copy exceeds CTA resource limits");
  }

  uint64_t* phase_flags(int component) {
    return reinterpret_cast<uint64_t*>(control_bytes_.data_ptr()) + component * config_.phase_words();
  }

  void submit_component(int component, cudaStream_t caller, bool wait_for_peers = false) {
    C10_CUDA_CHECK(cudaEventRecord(input_ready_, caller));
    C10_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, input_ready_, 0));
    auto* flags = phase_flags(component);
    auto* claims = task_claims_.data_ptr<int>() + component * config_.capacity;
    const auto* tasks = reinterpret_cast<const CopyTask*>(tasks_.data_ptr<int>());
    const auto& comm = registered_->device_comm_;
    publish_copy_phase<<<1, 256, config_.replicas * sizeof(int), copy_stream_>>>(comm, registered_->windows_.back(),
        flags, claims, tasks, control_.data_ptr<int>(), config_, component, generation_, wait_for_peers);
    copy_replica_weights<<<kCopyWorkers, kCopyThreads, copy_shared_bytes(config_.capacity), copy_stream_>>>(comm,
        reinterpret_cast<const uint64_t*>(registered_->device_windows_.data_ptr<int64_t>()),
        reinterpret_cast<const uint64_t*>(registered_->device_addresses_.data_ptr<int64_t>()),
        master_ranges_.data_ptr<int64_t>(), replica_ranges_.data_ptr<int64_t>(), flags, claims,
        tasks, control_.data_ptr<int>(), owners_.data_ptr<int>(), config_, layer_, component, generation_);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (++submitted_components_ == kComponents)
      C10_CUDA_CHECK(cudaEventRecord(copy_complete_, copy_stream_));
    queue_reader_wait(component);
  }

  void queue_reader_wait(int component) {
    const auto result = wait_value_(reinterpret_cast<CUstream>(reader_stream_),
        reinterpret_cast<CUdeviceptr>(phase_flags(component) + config_.readers_flag()),
        config_.reader_epoch_end(generation_), CU_STREAM_WAIT_VALUE_GEQ);
    TORCH_CHECK(result == CUDA_SUCCESS, "Replica reader wait failed with status ", static_cast<int>(result));
  }

  int device_ = 0, layer_ = 0, submitted_components_ = 0;
  uint64_t generation_ = 0;
  bool closed_ = false;
  WorkerConfig config_{};
  WaitValue wait_value_{};
  std::unique_ptr<DirectWeightWindows> registered_;
  torch::Tensor master_ranges_, replica_ranges_, control_bytes_, task_claims_;
  torch::Tensor tasks_, control_, owners_;
  std::array<torch::Tensor, kComponents> ready_flags_;
  cudaStream_t copy_stream_{}, reader_stream_{};
  cudaEvent_t input_ready_{}, arena_released_{}, copy_complete_{}, readers_complete_{};
};
}  // namespace infiepflow::overlap

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  using namespace infiepflow::overlap;
  pybind11::class_<ExpertWeightRuntime>(module, "ExpertWeightRuntime", pybind11::module_local())
      .def(pybind11::init<uint64_t, std::vector<torch::Tensor>, torch::Tensor, torch::Tensor>())
      .def("begin", &ExpertWeightRuntime::begin, pybind11::arg("layer"), pybind11::arg("tasks"),
           pybind11::arg("control"), pybind11::arg("owners"), pybind11::arg("schedule_ready"),
           pybind11::arg("after_dispatch") = false, pybind11::arg("backward") = false)
      .def("start_fc2", &ExpertWeightRuntime::start_fc2)
      .def("ready_signal", &ExpertWeightRuntime::ready_signal)
      .def("finish", &ExpertWeightRuntime::finish)
      .def("wait_sources", &ExpertWeightRuntime::wait_sources)
      .def("topology", &ExpertWeightRuntime::topology)
      .def("close", &ExpertWeightRuntime::close);
}
