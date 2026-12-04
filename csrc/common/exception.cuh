// Host-side error checks for native extensions. Device-only code can use device_assert.cuh.
#pragma once

#include <sstream>
#include <string>

#include <cuda_runtime.h>
#include <torch/extension.h>

#include "device_assert.cuh"

namespace infiepflow {

inline std::string format_cuda_error(cudaError_t error) {
  std::stringstream message;
  message << static_cast<int>(error) << " (" << cudaGetErrorName(error) << ", "
          << cudaGetErrorString(error) << ")";
  return message.str();
}

}  // namespace infiepflow

// Host-side condition that must hold for the operator to stay correct.
#define INFIEPFLOW_HOST_ASSERT(condition, ...) \
  TORCH_CHECK((condition), __FILE__, ":", __LINE__, ": ", ##__VA_ARGS__)

#ifndef CUDA_CHECK
#define CUDA_CHECK(command)                                                  \
  do {                                                                       \
    const cudaError_t infiepflow_cuda_result = (command);                       \
    TORCH_CHECK(infiepflow_cuda_result == cudaSuccess, __FILE__, ":", __LINE__, \
                ": CUDA runtime " #command ": ",                             \
                ::infiepflow::format_cuda_error(infiepflow_cuda_result));          \
  } while (0)
#endif

// Include the NCCL headers wherever NCCL_CHECK is used.
#ifndef NCCL_CHECK
#define NCCL_CHECK(command)                                                  \
  do {                                                                       \
    const ncclResult_t infiepflow_nccl_result = (command);                      \
    TORCH_CHECK(infiepflow_nccl_result == ncclSuccess, __FILE__, ":", __LINE__, \
                ": NCCL " #command ": ",                                     \
                ncclGetErrorString(infiepflow_nccl_result));                    \
  } while (0)
#endif
