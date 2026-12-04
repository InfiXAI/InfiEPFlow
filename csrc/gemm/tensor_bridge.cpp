// Bind CUDA weights and gradients once, then address token rows by expert count.
#include <ATen/Functions.h>
#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <memory>
#include <optional>
#include <unordered_set>
#include <vector>

extern "C" {
const char* infiepflow_gemm_error();
int infiepflow_gemm_bind_linear(void*, int, int, int, int);
int infiepflow_gemm_run_forward(void*, int, int, int, const int*, void* const*, void* const*,
                               void* const*, void*, const uint64_t*, uint64_t, int);
int infiepflow_gemm_run_backward(void*, int, int, int, const int*, void* const*, void* const*,
                                void* const*, void* const*, void* const*, void*, const int*,
                                const uint64_t*, uint64_t, int);
}

namespace {
using Tensors = std::vector<at::Tensor>;

// FC1, FC2 and their backward contexts share these invocation-owned counts.
struct PreparedSplits {
  std::vector<int> counts;
  std::vector<int64_t> offsets;
  int64_t total = 0;
  int max_expert_tokens;

  PreparedSplits(int groups, int capacity) : max_expert_tokens(capacity) {
    TORCH_CHECK(groups > 0 && capacity > 0, "Invalid expert count or capacity");
    counts.reserve(groups);
    offsets.reserve(groups);
  }

  PreparedSplits(const std::vector<int64_t>& input, int groups, int capacity)
      : PreparedSplits(groups, capacity) {
    TORCH_CHECK(input.size() == static_cast<size_t>(groups), "Incorrect expert count");
    for (auto tokens : input) append(tokens);
  }

  void append(int64_t tokens) {
    TORCH_CHECK(tokens >= 0 && tokens <= max_expert_tokens, "Token count outside prepared range");
    counts.push_back(static_cast<int>(tokens));
    offsets.push_back(total);
    total += tokens;
  }
};

std::shared_ptr<PreparedSplits> prepare_splits(const at::Tensor& counts, int groups, int capacity) {
  TORCH_CHECK(counts.device().is_cpu() && counts.dim() == 1 && counts.is_contiguous() &&
                  (counts.scalar_type() == at::kLong || counts.scalar_type() == at::kInt),
              "Expert counts must be contiguous CPU int32/int64");
  TORCH_CHECK(counts.numel() == groups, "Incorrect expert count");
  auto splits = std::make_shared<PreparedSplits>(groups, capacity);
  if (counts.scalar_type() == at::kLong) {
    const auto* data = counts.data_ptr<int64_t>();
    for (int i = 0; i < groups; ++i) splits->append(data[i]);
  } else {
    const auto* data = counts.data_ptr<int>();
    for (int i = 0; i < groups; ++i) splits->append(data[i]);
  }
  return splits;
}

void validate_matrix(const at::Tensor& tensor, int device, at::ScalarType dtype) {
  TORCH_CHECK(tensor.defined() && tensor.is_cuda() && tensor.get_device() == device &&
                  tensor.scalar_type() == dtype && tensor.dim() == 2 && tensor.is_contiguous(),
              "Unsupported GEMM operand device/dtype/shape/stride");
}

void validate_shape(const at::Tensor& tensor, int64_t rows, int64_t cols) {
  TORCH_CHECK(tensor.size(0) == rows && tensor.size(1) == cols, "Inconsistent GEMM matrix shape");
}

void validate_alignment(const at::Tensor& tensor) {
  TORCH_CHECK(!tensor.numel() || reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 256 == 0,
              "GEMM requires 256-byte aligned operands");
}

class BoundLinear {
 public:
  BoundLinear(uintptr_t context, int device, int capacity, const Tensors& weights,
              const Tensors& grads, int masters)
      : context_(reinterpret_cast<void*>(context)), device_(device), max_expert_tokens_(capacity),
        masters_(masters) {
    TORCH_CHECK(context_ && !weights.empty() && weights.size() <= INT_MAX &&
                    weights.size() == grads.size() && masters_ >= 0 &&
                    masters_ <= static_cast<int>(weights.size()),
                "Invalid bound grouped linear operands");
    groups_ = static_cast<int>(weights.size());
    validate_matrix(weights[0], device_, at::kBFloat16);
    TORCH_CHECK(weights[0].size(0) <= INT_MAX && weights[0].size(1) <= INT_MAX,
                "Bound linear dimensions exceed int32");
    out_features_ = weights[0].size(0);
    in_features_ = weights[0].size(1);
    TORCH_CHECK(out_features_ > 0 && in_features_ > 0 && out_features_ % 128 == 0 && in_features_ % 128 == 0,
                "Bound linear requires feature sizes divisible by 128");
    TORCH_CHECK(infiepflow_gemm_bind_linear(context_, device_, capacity, out_features_, in_features_) == 0,
                infiepflow_gemm_error());
    std::unordered_set<c10::StorageImpl*> seen;
    for (int i = 0; i < groups_; ++i) {
      validate_matrix(weights[i], device_, at::kBFloat16);
      validate_matrix(grads[i], device_, at::kFloat);
      for (const auto* tensor : {&weights[i], &grads[i]}) {
        validate_shape(*tensor, out_features_, in_features_);
        validate_alignment(*tensor);
        if (seen.insert(tensor->storage().unsafeGetStorageImpl()).second) storage_owners_.push_back(*tensor);
      }
      weight_ptrs_.push_back(weights[i].data_ptr());
      main_grad_ptrs_.push_back(grads[i].data_ptr());
    }
    // Master gradients accumulate across microbatches; replicas overwrite.
    accumulate_master_.assign(groups_, 0);
    std::fill_n(accumulate_master_.begin(), masters_, 1);
  }

  at::Tensor forward_prepared(const at::Tensor& input, const std::shared_ptr<PreparedSplits>& splits) {
    return forward(input, splits, {}, 0);
  }

  at::Tensor forward_flags(const at::Tensor& input, const std::shared_ptr<PreparedSplits>& splits,
                           const at::Tensor& flags, uint64_t generation) {
    validate_ready_flags(flags, generation);
    return forward(input, splits, flags, generation);
  }

  at::Tensor backward_prepared(const at::Tensor& input, const at::Tensor& dy,
                               const std::shared_ptr<PreparedSplits>& splits, bool accumulate, bool needs_dgrad,
                               const std::optional<at::Tensor>& flags, uint64_t generation) {
    validate_splits(splits);
    validate_activation(input, splits->total, in_features_);
    validate_activation(dy, splits->total, out_features_);
    c10::cuda::CUDAGuard guard(device_);
    const auto stream = c10::cuda::getCurrentCUDAStream(device_);
    auto dx = needs_dgrad ? at::empty_like(input) : at::Tensor();
    auto pointers = std::vector<void*>(size_t(groups_) * (needs_dgrad ? 3 : 2));
    auto** inputs = pointers.data();
    auto** output_grads = inputs + groups_;
    auto** input_grads = needs_dgrad ? output_grads + groups_ : nullptr;
    set_row_pointers(input, *splits, in_features_, inputs);
    set_row_pointers(dy, *splits, out_features_, output_grads);
    record(input, stream);
    record(dy, stream);
    record_bound(stream);
    if (needs_dgrad) {
      validate_alignment(dx);
      set_row_pointers(dx, *splits, in_features_, input_grads);
      record(dx, stream);
    }
    const uint64_t* ready_flags = nullptr;
    if (flags && needs_dgrad) {
      validate_ready_flags(*flags, generation);
      record(*flags, stream);
      ready_flags = reinterpret_cast<const uint64_t*>(flags->data_ptr());
    }
    const int* mask = accumulate ? accumulate_master_.data() : nullptr;
    TORCH_CHECK(infiepflow_gemm_run_backward(context_, in_features_, out_features_, groups_,
                    splits->counts.data(), weight_ptrs_.data(), inputs, output_grads, input_grads,
                    main_grad_ptrs_.data(), stream.stream(), mask, ready_flags, generation, masters_) == 0,
                infiepflow_gemm_error());
    return dx;
  }

  void invalidate() { context_ = nullptr; }

 private:
  void validate_ready_flags(const at::Tensor& flags, uint64_t generation) const {
    TORCH_CHECK(flags.defined() && flags.is_cuda() && flags.get_device() == device_ &&
                    flags.scalar_type() == at::kLong && flags.dim() == 1 && flags.is_contiguous() &&
                    flags.numel() == groups_ - masters_ && flags.numel() > 0 && generation > 0 &&
                    reinterpret_cast<uintptr_t>(flags.data_ptr()) % 8 == 0,
                "Invalid replica ready flags device/dtype/shape/generation");
  }

  at::Tensor forward(const at::Tensor& input, const std::shared_ptr<PreparedSplits>& splits,
                     const at::Tensor& flags, uint64_t generation) {
    validate_splits(splits);
    validate_activation(input, splits->total, in_features_);
    c10::cuda::CUDAGuard guard(device_);
    const auto stream = c10::cuda::getCurrentCUDAStream(device_);
    auto output = at::empty({splits->total, out_features_}, input.options());
    validate_alignment(output);
    auto pointers = std::vector<void*>(size_t(groups_) * 2);
    auto** inputs = pointers.data();
    auto** outputs = inputs + groups_;
    set_row_pointers(input, *splits, in_features_, inputs);
    set_row_pointers(output, *splits, out_features_, outputs);
    record(input, stream);
    record(output, stream);
    record_bound(stream);
    const uint64_t* ready_flags = nullptr;
    if (flags.defined()) {
      record(flags, stream);
      ready_flags = reinterpret_cast<const uint64_t*>(flags.data_ptr());
    }
    TORCH_CHECK(infiepflow_gemm_run_forward(context_, out_features_, in_features_, groups_,
                    splits->counts.data(), weight_ptrs_.data(), inputs, outputs, stream.stream(),
                    ready_flags, generation, masters_) == 0, infiepflow_gemm_error());
    return output;
  }

  void validate_splits(const std::shared_ptr<PreparedSplits>& splits) const {
    TORCH_CHECK(context_, "Bound grouped GEMM is closed");
    TORCH_CHECK(splits && splits->counts.size() == static_cast<size_t>(groups_) &&
                    splits->max_expert_tokens == max_expert_tokens_,
                "Prepared splits have incompatible expert count/capacity");
  }

  void validate_activation(const at::Tensor& tensor, int64_t rows, int cols) const {
    validate_matrix(tensor, device_, at::kBFloat16);
    validate_shape(tensor, rows, cols);
    validate_alignment(tensor);
  }

  static void set_row_pointers(const at::Tensor& tensor, const PreparedSplits& splits,
                               int cols, void** pointers) {
    auto* base = static_cast<char*>(tensor.data_ptr());
    // Multiples of 128 BF16 elements preserve 256-byte alignment at every row.
    for (size_t i = 0; i < splits.offsets.size(); ++i) {
      const size_t offset = splits.offsets[i] * cols * sizeof(at::BFloat16);
      pointers[i] = offset ? base + offset : base;
    }
  }

  static void record(const at::Tensor& tensor, c10::cuda::CUDAStream stream) {
    c10::cuda::CUDACachingAllocator::recordStream(tensor.storage().data_ptr(), stream);
  }

  void record_bound(c10::cuda::CUDAStream stream) {
    for (const auto& tensor : storage_owners_) record(tensor, stream);
  }

  void* context_;
  int device_, max_expert_tokens_, masters_, groups_, out_features_, in_features_;
  Tensors storage_owners_;
  std::vector<int> accumulate_master_;
  std::vector<void*> weight_ptrs_, main_grad_ptrs_;
};
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  pybind11::class_<PreparedSplits, std::shared_ptr<PreparedSplits>>(module, "PreparedSplits")
      .def(pybind11::init<const std::vector<int64_t>&, int, int>())
      .def_readonly("counts", &PreparedSplits::counts)
      .def_readonly("total", &PreparedSplits::total);
  module.def("prepare_splits", &prepare_splits, pybind11::call_guard<pybind11::gil_scoped_release>());
  pybind11::class_<BoundLinear>(module, "BoundLinear")
      .def(pybind11::init<uintptr_t, int, int, const Tensors&, const Tensors&, int>())
      .def("forward_prepared", &BoundLinear::forward_prepared, pybind11::call_guard<pybind11::gil_scoped_release>())
      .def("forward_flags", &BoundLinear::forward_flags, pybind11::call_guard<pybind11::gil_scoped_release>())
      .def("backward_prepared", &BoundLinear::backward_prepared, pybind11::arg("input"), pybind11::arg("dy"),
           pybind11::arg("splits"), pybind11::arg("accumulate"), pybind11::arg("needs_dgrad"),
           pybind11::arg("flags") = pybind11::none(), pybind11::arg("generation") = 0,
           pybind11::call_guard<pybind11::gil_scoped_release>())
      .def("invalidate", &BoundLinear::invalidate);
}
