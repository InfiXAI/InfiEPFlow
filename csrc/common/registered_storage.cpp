#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <nccl.h>

torch::Tensor allocate(int64_t elements, int device) {
  TORCH_CHECK(elements > 0, "Empty registered parameter buffer");
  c10::cuda::CUDAGuard guard(device);
  void* memory = nullptr;
  auto result = ncclMemAlloc(&memory, size_t(elements) * 2);
  TORCH_CHECK(result == ncclSuccess, "NCCL parameter allocation: ", ncclGetErrorString(result));
  auto options = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA, device);
  auto tensor = torch::from_blob(memory, {elements}, [device](void* pointer) {
    c10::cuda::CUDAGuard guard(device);
    ncclMemFree(pointer);
  }, options);
  tensor.zero_();
  return tensor;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("allocate", &allocate);
}
