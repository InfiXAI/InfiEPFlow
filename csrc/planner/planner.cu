// Single-node online placement and token assignment planner.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <memory>
#include <limits>
#include "../common/exception.cuh"
#include "placement/solver.cuh"
#include "rank_info.cuh"
#include "assignment.cuh"
#include "metadata_window.cuh"
#include "repair.cuh"

namespace infiepflow::planner {

class Placement {
 public:
  torch::Tensor logical, local_counts, counts;
  torch::Tensor status, assigned_routes, reverse, selected, candidate_endpoints;
  torch::Tensor rank_info_partials, quota, expert_to_slot, slot_to_expert, prefixes, targets;
  torch::Tensor destination_ranks, assignment_metric_partials;
  torch::Tensor count_packet, pair_counts, next_rank_info_row;
  torch::Tensor order, placement_workspace;
  PlannerGeometry geometry;
  RankInfoLaunchConfig rank_info_launch;
  PlacementLaunchConfig placement_launch;
  AssignmentLaunchConfig assignment_launch;
  int tokens, topk, source, cap;

  Placement(torch::Tensor input, int rank, int max_rank_load, int inter_node_weight, PlannerGeometry geometry)
      : logical(input), geometry(geometry), source(rank), cap(max_rank_load) {
    const int R = geometry.ranks, E = geometry.experts;
    const int candidates = geometry.candidates();
    INFIEPFLOW_HOST_ASSERT((R == 2 || R == 4 || R == 8) && E >= 32 && E <= kMaxExperts && E % 32 == 0,
        "planner requires EP2, EP4, or EP8 and 32 through 288 experts in multiples of 32");
    INFIEPFLOW_HOST_ASSERT(input.is_cuda() && input.scalar_type() == torch::kInt64 &&
        input.is_contiguous() && input.dim() == 2 && input.size(0) > 0 &&
        input.size(1) > 0 && input.size(1) <= 32 && rank >= 0 && rank < R &&
        inter_node_weight > 0 &&
        input.numel() <= std::numeric_limits<int>::max() / std::max(R, candidates),
        "invalid logical input or parameters");
    INFIEPFLOW_HOST_ASSERT(cap >= input.numel() && cap <= input.numel() * R,
        "planner max_rank_load must be between the mean and total EP load");
    c10::cuda::CUDAGuard guard(logical.device());
    // Bound global counts and candidate edge indices before narrowing.
    tokens = static_cast<int>(input.size(0));
    topk = static_cast<int>(input.size(1));
    const auto int_options = input.options().dtype(torch::kInt32);
    counts = torch::empty({R, E}, int_options);
    placement_workspace = torch::empty({int64_t(sizeof(PlacementWorkspace))},
                                       input.options().dtype(torch::kUInt8));
    count_packet = torch::empty({geometry.pair_packet_size()}, int_options);
    local_counts = count_packet.narrow(0, 0, E);
    pair_counts = torch::empty({E, E}, int_options);
    next_rank_info_row = torch::zeros({1}, int_options);
    CUDA_CHECK(configure_rank_info(tokens, topk, geometry, &rank_info_launch));
    rank_info_partials = torch::empty({rank_info_launch.blocks, E}, int_options);
    order = torch::empty({tokens, topk}, int_options);
    quota = torch::empty({candidates, R, R, E}, int_options);
    expert_to_slot = torch::empty({candidates, R, E}, int_options);
    slot_to_expert = torch::empty({candidates, 2 * E}, int_options);
    prefixes = torch::empty({candidates, E, R}, int_options);
    targets = torch::empty_like(prefixes);
    status = torch::empty({candidates}, int_options);
    CUDA_CHECK(configure_assignment(tokens, topk, input.get_device(), geometry, &assignment_launch));
    destination_ranks = torch::empty({candidates, tokens, topk}, input.options().dtype(torch::kUInt8));
    assignment_metric_partials = torch::empty(
        {candidates, assignment_launch.blocks_per_candidate, assignment_metric_fields(geometry)}, int_options);
    assigned_routes = torch::empty_like(input);
    reverse = torch::empty({2 * E}, int_options);
    selected = torch::empty({1}, int_options);
    candidate_endpoints = torch::empty({candidates, geometry.endpoint_fields()}, int_options);
    placement_launch = placement_launch_config(geometry);
    constexpr auto max_launch = placement_launch_config({kMaxRanks, kMaxExperts});
    CUDA_CHECK(cudaFuncSetAttribute(build_placement_candidates,
        cudaFuncAttributeMaxDynamicSharedMemorySize, max_launch.shared_bytes));
    int resident = 0, sms = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &resident, build_placement_candidates, placement_launch.threads, placement_launch.shared_bytes));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, input.get_device()));
    INFIEPFLOW_HOST_ASSERT(resident * sms >= placement_launch.blocks,
        "Insufficient cooperative residency for infiepflow placement construction");
  }

  void get_rank_info(WindowView window, size_t window_offset, cudaStream_t stream) {
    RankInfoBuffers buffers{logical.data_ptr<int64_t>(), rank_info_partials.data_ptr<int>(), order.data_ptr<int>(),
        count_packet.data_ptr<int>(), counts.data_ptr<int>(), pair_counts.data_ptr<int>(),
        next_rank_info_row.data_ptr<int>(), window_offset};
    CUDA_CHECK(launch_rank_info(rank_info_launch, buffers, tokens, topk, geometry, window, stream));
  }

  void construct_placements(cudaStream_t stream) {
    const int* expert_counts = counts.data_ptr<int>();
    const int* expert_pairs = pair_counts.data_ptr<int>();
    int* candidate_quotas = quota.data_ptr<int>();
    int* candidate_status = status.data_ptr<int>();
    int* candidate_expert_to_slot = expert_to_slot.data_ptr<int>();
    int* candidate_slot_to_expert = slot_to_expert.data_ptr<int>();
    int* local_prefixes = prefixes.data_ptr<int>();
    int* local_targets = targets.data_ptr<int>();
    auto* workspace = reinterpret_cast<PlacementWorkspace*>(placement_workspace.data_ptr());
    void* args[] = {&expert_counts, &candidate_quotas, &candidate_status, &candidate_expert_to_slot,
                   &candidate_slot_to_expert, &cap, &expert_pairs, &topk, &workspace, &source,
                   &local_prefixes, &local_targets, &geometry};
    CUDA_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(build_placement_candidates),
        placement_launch.blocks, placement_launch.threads, args, placement_launch.shared_bytes, stream));
  }

  void assign_and_select(WindowView window, cudaStream_t stream) {
    AssignmentBuffers buffers{logical.data_ptr<int64_t>(), order.data_ptr<int>(),
        quota.data_ptr<int>(), expert_to_slot.data_ptr<int>(), slot_to_expert.data_ptr<int>(),
        status.data_ptr<int>(),
        prefixes.data_ptr<int>(), targets.data_ptr<int>(), destination_ranks.data_ptr<uint8_t>(),
        assignment_metric_partials.data_ptr<int>(), assigned_routes.data_ptr<int64_t>(), reverse.data_ptr<int>(),
        selected.data_ptr<int>(), candidate_endpoints.data_ptr<int>()};
    CUDA_CHECK(launch_assignment_and_select(
        assignment_launch, buffers, tokens, topk, source, cap, geometry, window, stream));
  }
};

class Planner {
 public:
  Planner(torch::Tensor input, uint64_t comm, int rank, int max_rank_load, int inter_node_weight,
          int ranks, int experts)
      : placement_(input, rank, max_rank_load, inter_node_weight, {ranks, experts}) {
    c10::cuda::CUDAGuard guard(input.device());
    const auto geometry = placement_.geometry;
    repair_ = std::make_unique<repair::Repair>(input, placement_.assigned_routes, placement_.reverse,
        placement_.candidate_endpoints, placement_.selected, rank, geometry);
    slot_counts_ = torch::empty({2 * experts}, input.options().dtype(torch::kInt32));
    const int scratch_ints = std::max(
        geometry.candidates() * assignment_metric_fields(geometry), repair::Repair::window_ints(geometry));
    metadata_window_ = std::make_unique<MetadataWindow>(
        reinterpret_cast<ncclComm_t>(comm), rank, input.get_device(), scratch_ints, geometry);
  }

  ~Planner() { close(); }

  const torch::Tensor& physical() const { return repair_->physical; }
  const torch::Tensor& reverse() const { return placement_.reverse; }
  const torch::Tensor& selected() const { return placement_.selected; }
  const torch::Tensor& endpoints() const { return repair_->endpoints; }
  const torch::Tensor& slot_counts() const { return slot_counts_; }
  const torch::Tensor& order() const { return placement_.order; }
  const torch::Tensor& local_counts() const { return placement_.local_counts; }
  const torch::Tensor& counts() const { return placement_.counts; }
  const torch::Tensor& pair_counts() const { return placement_.pair_counts; }
  const torch::Tensor& count_packet() const { return placement_.count_packet; }
  const torch::Tensor& status() const { return placement_.status; }
  const torch::Tensor& candidate_endpoints() const { return placement_.candidate_endpoints; }

  void run() {
    INFIEPFLOW_HOST_ASSERT(metadata_window_, "infiepflow planner is closed");
    c10::cuda::CUDAGuard guard(placement_.logical.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    // 1. Collect and exchange routing statistics.
    const auto window = metadata_window_->view();
    placement_.get_rank_info(window, metadata_window_->rank_info_offset(), stream);

    // 2. Build candidate replica placements and quotas.
    placement_.construct_placements(stream);

    // 3. Assign edges, score candidates through LSA, and publish the winner.
    placement_.assign_and_select(window, stream);

    // 4. Refine the selected assignment and publish final routing and slot counts.
    repair_->refine_routes(window, slot_counts_, stream);
  }

  void close() noexcept {
    metadata_window_.reset();
  }

 private:
  Placement placement_;
  std::unique_ptr<repair::Repair> repair_;
  torch::Tensor slot_counts_;
  std::unique_ptr<MetadataWindow> metadata_window_;
};
}  // namespace infiepflow::planner

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  using namespace infiepflow::planner;
  pybind11::class_<Planner>(m, "Planner", pybind11::module_local())
      .def(pybind11::init<torch::Tensor, uint64_t, int, int, int, int, int>(),
          pybind11::arg("input"), pybind11::arg("comm"), pybind11::arg("rank"),
          pybind11::arg("max_rank_load"), pybind11::arg("inter_node_weight"),
          pybind11::arg("ranks"), pybind11::arg("experts"))
      .def("run", &Planner::run)
      .def("close", &Planner::close)
      .def_property_readonly("local_counts", &Planner::local_counts)
      .def_property_readonly("counts", &Planner::counts)
      .def_property_readonly("count_packet", &Planner::count_packet)
      .def_property_readonly("pair_counts", &Planner::pair_counts)
      .def_property_readonly("order", &Planner::order)
      .def_property_readonly("physical", &Planner::physical)
      .def_property_readonly("reverse", &Planner::reverse)
      .def_property_readonly("selected", &Planner::selected)
      .def_property_readonly("endpoints", &Planner::endpoints)
      .def_property_readonly("slot_counts", &Planner::slot_counts)
      .def_property_readonly("status", &Planner::status)
      .def_property_readonly("candidate_endpoints", &Planner::candidate_endpoints);
}
