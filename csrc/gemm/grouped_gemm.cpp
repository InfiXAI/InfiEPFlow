// Host-side submission of BF16 cuBLASLt GEMMs with FP32 accumulation.
#include <cublasLt.h>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
thread_local std::string error;
constexpr int kComputeStreams = 4;
enum class GemmLayout { Forward, Dgrad, Wgrad };

void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void check(cublasStatus_t status) {
  if (status != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error("cuBLAS status " + std::to_string(status));
}

constexpr char kTableMagic[8] = {'C', 'F', 'G', 'T', 'B', 'L', '0', '1'};

uint64_t fnv1a(const void* data, size_t bytes) {
  const auto* p = static_cast<const unsigned char*>(data);
  uint64_t hash = 1469598103934665603ull;
  for (size_t i = 0; i < bytes; ++i) {
    hash ^= p[i];
    hash *= 1099511628211ull;
  }
  return hash;
}

struct Buffer {
  void* ptr = nullptr;
  explicit Buffer(size_t bytes) { check(cudaMalloc(&ptr, bytes)); }
  ~Buffer() { if (ptr) cudaFree(ptr); }
};

struct GemmPlan {
  GemmLayout layout;
  int n, k;
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, d = nullptr;
  std::vector<cublasLtMatmulHeuristicResult_t> algorithms;
  size_t required_workspace_bytes = 0;

  GemmPlan(GemmLayout layout, int n, int k) : layout(layout), n(n), k(k) {}
  ~GemmPlan() {
    if (d) cublasLtMatrixLayoutDestroy(d);
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (a) cublasLtMatrixLayoutDestroy(a);
    if (op) cublasLtMatmulDescDestroy(op);
  }

  void set_tokens(uint64_t tokens) {
    // Forward/dgrad vary output rows. Wgrad varies the reduction dimension.
    check(cublasLtMatrixLayoutSetAttribute(b, CUBLASLT_MATRIX_LAYOUT_COLS, &tokens, sizeof(tokens)));
    check(cublasLtMatrixLayoutSetAttribute(layout == GemmLayout::Wgrad ? a : d,
                                          CUBLASLT_MATRIX_LAYOUT_COLS, &tokens, sizeof(tokens)));
  }
};

struct GemmContext {
  using WaitValue64 = CUresult (CUDAAPI *)(CUstream, CUdeviceptr, cuuint64_t, unsigned int);
  WaitValue64 wait_value = nullptr;
  cublasLtHandle_t handle = nullptr;
  std::array<cudaStream_t, kComputeStreams> streams{};
  std::array<cudaEvent_t, kComputeStreams> done{};
  std::array<void*, kComputeStreams> workspaces{};
  std::vector<cudaStream_t> replica_streams;
  std::vector<cudaEvent_t> replica_done;
  std::vector<void*> replica_workspaces;
  cudaEvent_t ready = nullptr;
  std::map<std::tuple<GemmLayout, int, int>, std::unique_ptr<GemmPlan>> plans;
  int device, max_expert_tokens;
  size_t workspace_bytes;
  size_t replica_workspace_bytes = 0;
  std::string cache_dir;
  std::string device_key;
  std::mutex mutex;

  GemmContext(int device, int max_expert_tokens, size_t bytes, const char* cache_dir)
      : device(device), max_expert_tokens(max_expert_tokens), workspace_bytes(bytes), cache_dir(cache_dir) {
    if (max_expert_tokens < 1 || !bytes) throw std::invalid_argument("Invalid capacity/workspace");
  }

  void initialize() {
    check(cudaSetDevice(device));
    check(cublasLtCreate(&handle));
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, device));
    int runtime = 0, driver = 0;
    check(cudaRuntimeGetVersion(&runtime));
    check(cudaDriverGetVersion(&driver));
    device_key = std::string(prop.name) + "|sm" + std::to_string(prop.major) + std::to_string(prop.minor) +
        "|mp" + std::to_string(prop.multiProcessorCount) + "|l2" + std::to_string(prop.l2CacheSize) +
        "|cublasLt" + std::to_string(cublasLtGetVersion()) + "|rt" + std::to_string(runtime) +
        "|drv" + std::to_string(driver) + "|result" + std::to_string(sizeof(cublasLtMatmulHeuristicResult_t));
    check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    for (int i = 0; i < kComputeStreams; ++i) {
      check(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
      check(cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming));
      check(cudaMalloc(&workspaces[i], workspace_bytes));
    }
  }

  void prepare_replicas(int count) {
    std::lock_guard<std::mutex> lock(mutex);
    if (count < 1 || count > 256) throw std::invalid_argument("Invalid replica stream count");
    if (!replica_streams.empty()) {
      if (static_cast<int>(replica_streams.size()) != count)
        throw std::invalid_argument("Replica streams already configured");
      return;
    }
    check(cudaSetDevice(device));
    bool has_forward_plan = false;
    // Replica streams run forward and dgrad. Allocate their workspace
    // from actual requirements while retaining the original selection budget.
    for (const auto& entry : plans) {
      if (entry.second->layout == GemmLayout::Wgrad) continue;
      has_forward_plan |= entry.second->layout == GemmLayout::Forward;
      replica_workspace_bytes = std::max(replica_workspace_bytes, entry.second->required_workspace_bytes);
    }
    if (!has_forward_plan) throw std::invalid_argument("Prepare forward shapes before replica streams");

    cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
#if CUDART_VERSION >= 13000
    check(cudaGetDriverEntryPointByVersion("cuStreamWaitValue64", reinterpret_cast<void**>(&wait_value),
                                           11070, cudaEnableDefault, &status));
#else
    check(cudaGetDriverEntryPoint("cuStreamWaitValue64", reinterpret_cast<void**>(&wait_value),
                                  cudaEnableDefault, &status));
#endif
    if (status != cudaDriverEntryPointSuccess || !wait_value)
      throw std::runtime_error("Expert-ready GEMM requires cuStreamWaitValue64");
    replica_streams.resize(count, nullptr);
    replica_done.resize(count, nullptr);
    replica_workspaces.resize(count, nullptr);
    for (int i = 0; i < count; ++i) {
      check(cudaStreamCreateWithFlags(&replica_streams[i], cudaStreamNonBlocking));
      check(cudaEventCreateWithFlags(&replica_done[i], cudaEventDisableTiming));
      if (replica_workspace_bytes) check(cudaMalloc(&replica_workspaces[i], replica_workspace_bytes));
    }
  }

  void synchronize_workers(bool replica_workers) {
    cudaSetDevice(device);
    for (auto stream : streams) if (stream) cudaStreamSynchronize(stream);
    if (replica_workers)
      for (auto stream : replica_streams) if (stream) cudaStreamSynchronize(stream);
  }

  ~GemmContext() {
    synchronize_workers(true);
    for (auto event : replica_done) if (event) cudaEventDestroy(event);
    for (auto stream : replica_streams) if (stream) cudaStreamDestroy(stream);
    for (auto workspace : replica_workspaces) if (workspace) cudaFree(workspace);
    plans.clear();
    for (int i = 0; i < kComputeStreams; ++i) {
      if (done[i]) cudaEventDestroy(done[i]);
      if (streams[i]) cudaStreamDestroy(streams[i]);
      if (workspaces[i]) cudaFree(workspaces[i]);
    }
    if (ready) cudaEventDestroy(ready);
    if (handle) cublasLtDestroy(handle);
  }

  void prepare(int layout_id, int n, int k) {
    std::lock_guard<std::mutex> lock(mutex);
    if (layout_id < 0 || layout_id > 2 || n <= 0 || k <= 0 || n % 128 || k % 128)
      throw std::invalid_argument("Unsupported GEMM geometry");
    const auto layout = static_cast<GemmLayout>(layout_id);
    const auto key = std::make_tuple(layout, n, k);
    if (plans.count(key)) return;
    // CUDA Graph replay retains workspace addresses.
    if (layout != GemmLayout::Wgrad && !replica_streams.empty())
      throw std::invalid_argument("Prepare all forward and dgrad shapes before replica streams");
    check(cudaSetDevice(device));
    auto plan = std::make_unique<GemmPlan>(layout, n, k);
    const bool forward = layout == GemmLayout::Forward;
    const bool wgrad = layout == GemmLayout::Wgrad;
    check(cublasLtMatmulDescCreate(&plan->op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t ta = forward ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t tb = wgrad ? CUBLAS_OP_T : CUBLAS_OP_N;
    check(cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    check(cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    check(cublasLtMatrixLayoutCreate(&plan->a, CUDA_R_16BF,
                                     forward ? k : n, forward ? n : (wgrad ? 1 : k), forward ? k : n));
    check(cublasLtMatrixLayoutCreate(&plan->b, CUDA_R_16BF, k, 1, k));
    check(cublasLtMatrixLayoutCreate(&plan->d, wgrad ? CUDA_R_32F : CUDA_R_16BF, n, wgrad ? k : 1, n));
    plan->algorithms.resize(static_cast<size_t>(max_expert_tokens) + 1);
    const std::string table_key = device_key + "|layout" + std::to_string(layout_id) + "|n" + std::to_string(n) +
        "|k" + std::to_string(k) + "|max_m" + std::to_string(max_expert_tokens) +
        "|sm_target0|workspace" + std::to_string(workspace_bytes) + "|align256|bf16_f32acc_v1";
    const bool loaded = load_table(*plan, table_key);
    if (!loaded) {
      cublasLtMatmulPreference_t preference = nullptr;
      check(cublasLtMatmulPreferenceCreate(&preference));
      const auto destroy = [](cublasLtMatmulPreference_t p) { cublasLtMatmulPreferenceDestroy(p); };
      std::unique_ptr<std::remove_pointer_t<cublasLtMatmulPreference_t>, decltype(destroy)>
          preference_owner(preference, destroy);
      check(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                &workspace_bytes, sizeof(workspace_bytes)));
      const uint32_t alignment = 256;
      for (auto attr : {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                        CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES})
        check(cublasLtMatmulPreferenceSetAttribute(preference, attr, &alignment, sizeof(alignment)));
      for (int tokens = 1; tokens <= max_expert_tokens; ++tokens) {
        plan->set_tokens(tokens);
        int count = 0;
        auto& choice = plan->algorithms[tokens];
        check(cublasLtMatmulAlgoGetHeuristic(handle, plan->op, plan->a, plan->b, plan->d, plan->d,
                                            preference, 1, &choice, &count));
        if (!count || choice.state != CUBLAS_STATUS_SUCCESS)
          throw std::runtime_error("No GEMM algorithm for tokens=" + std::to_string(tokens));
      }
    }
    std::set<std::string> algorithms;
    std::vector<int> representatives;
    for (int tokens = 1; tokens <= max_expert_tokens; ++tokens) {
      const auto& choice = plan->algorithms[tokens];
      plan->required_workspace_bytes = std::max(plan->required_workspace_bytes, choice.workspaceSize);
      if (algorithms.emplace(reinterpret_cast<const char*>(&choice.algo), sizeof(choice.algo)).second)
        representatives.push_back(tokens);
    }
    if (!loaded) store_table(*plan, table_key);
    const size_t a_bytes = static_cast<size_t>(n) * (wgrad ? max_expert_tokens : k) * 2;
    const size_t b_bytes = static_cast<size_t>(k) * max_expert_tokens * 2;
    const size_t d_bytes = static_cast<size_t>(n) * (wgrad ? k * 4ULL : max_expert_tokens * 2ULL);
    Buffer a(a_bytes), b(b_bytes), d(d_bytes);
    check(cudaMemsetAsync(a.ptr, 0, a_bytes, streams[0]));
    check(cudaMemsetAsync(b.ptr, 0, b_bytes, streams[0]));
    check(cudaMemsetAsync(d.ptr, 0, d_bytes, streams[0]));
    for (float beta : {0.f, 1.f}) {
      if (beta && !wgrad) continue;
      for (int tokens : representatives)
        matmul(*plan, tokens, a.ptr, b.ptr, d.ptr, beta, streams[0], workspaces[0], workspace_bytes);
    }
    check(cudaStreamSynchronize(streams[0]));
    plans.emplace(key, std::move(plan));
  }

  std::string table_path(const std::string& key) const {
    char name[64];
    std::snprintf(name, sizeof(name), "/gemm_table_%016llx.bin",
                  static_cast<unsigned long long>(fnv1a(key.data(), key.size())));
    return cache_dir + name;
  }

  bool load_table(GemmPlan& plan, const std::string& key) {
    if (cache_dir.empty()) return false;
    std::ifstream in(table_path(key), std::ios::binary);
    if (!in) return false;
    char magic[8];
    uint64_t key_bytes = 0, entries = 0, digest = 0;
    in.read(magic, 8);
    in.read(reinterpret_cast<char*>(&key_bytes), 8);
    if (!in || std::memcmp(magic, kTableMagic, 8) || key_bytes != key.size()) return false;
    std::string stored(key_bytes, '\0');
    in.read(stored.data(), key_bytes);
    in.read(reinterpret_cast<char*>(&entries), 8);
    if (!in || stored != key || entries != plan.algorithms.size()) return false;
    const size_t bytes = entries * sizeof(plan.algorithms[0]);
    in.read(reinterpret_cast<char*>(plan.algorithms.data()), bytes);
    in.read(reinterpret_cast<char*>(&digest), 8);
    if (!in || digest != fnv1a(plan.algorithms.data(), bytes)) return false;

    // Check the two endpoints of each contiguous run of the same algorithm.
    for (int first = 1; first <= max_expert_tokens;) {
      int last = first;
      while (last < max_expert_tokens &&
             !std::memcmp(&plan.algorithms[last + 1].algo, &plan.algorithms[first].algo,
                          sizeof(plan.algorithms[first].algo)))
        ++last;
      for (int tokens : {first, last}) {
        const auto& choice = plan.algorithms[tokens];
        cublasLtMatmulHeuristicResult_t checked{};
        plan.set_tokens(tokens);
        if (choice.state != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulAlgoCheck(handle, plan.op, plan.a, plan.b, plan.d, plan.d,
                                    &choice.algo, &checked) != CUBLAS_STATUS_SUCCESS ||
            checked.workspaceSize > workspace_bytes)
          return false;
      }
      first = last + 1;
    }
    return true;
  }

  void store_table(const GemmPlan& plan, const std::string& key) {
    if (cache_dir.empty()) return;
    const std::string path = table_path(key);
    std::string temp = path + ".tmp.XXXXXX";
    const int fd = mkstemp(temp.data());
    if (fd < 0) return;
    close(fd);
    std::ofstream out(temp, std::ios::binary | std::ios::trunc);
    const uint64_t key_bytes = key.size(), entries = plan.algorithms.size();
    const size_t bytes = entries * sizeof(plan.algorithms[0]);
    const uint64_t digest = fnv1a(plan.algorithms.data(), bytes);
    out.write(kTableMagic, 8);
    out.write(reinterpret_cast<const char*>(&key_bytes), 8);
    out.write(key.data(), key_bytes);
    out.write(reinterpret_cast<const char*>(&entries), 8);
    out.write(reinterpret_cast<const char*>(plan.algorithms.data()), bytes);
    out.write(reinterpret_cast<const char*>(&digest), 8);
    out.close();
    if (!out || std::rename(temp.c_str(), path.c_str())) std::remove(temp.c_str());
  }

  GemmPlan& require_plan(GemmLayout layout, int n, int k) {
    auto found = plans.find({layout, n, k});
    if (found == plans.end()) throw std::invalid_argument("Prepare GEMM shape before binding");
    return *found->second;
  }

  void bind_linear(int binding_device, int capacity, int n, int k) {
    std::lock_guard<std::mutex> lock(mutex);
    if (device != binding_device || capacity != max_expert_tokens)
      throw std::invalid_argument("GEMM binding device/capacity differs from its context");
    require_plan(GemmLayout::Forward, n, k);
    require_plan(GemmLayout::Dgrad, k, n);
    require_plan(GemmLayout::Wgrad, k, n);
  }

  void begin(cudaStream_t caller, int used) {
    check(cudaEventRecord(ready, caller));
    for (int i = 0; i < used; ++i) check(cudaStreamWaitEvent(streams[i], ready, 0));
  }

  void join(cudaStream_t caller, int used) {
    for (int i = 0; i < used; ++i) {
      check(cudaEventRecord(done[i], streams[i]));
      check(cudaStreamWaitEvent(caller, done[i], 0));
    }
  }

  void matmul(GemmPlan& plan, int tokens, const void* a, const void* b, void* d, float beta,
              cudaStream_t stream, void* workspace, size_t bytes) {
    const float alpha = 1.f;
    plan.set_tokens(tokens);
    check(cublasLtMatmul(handle, plan.op, &alpha, a, plan.a, b, plan.b, &beta, d, plan.d,
                        d, plan.d, &plan.algorithms[tokens].algo, workspace, bytes, stream));
  }

  void enqueue(GemmPlan& plan, int groups, const int* counts, void* const* a, void* const* b,
               void* const* d, const int* accumulate) {
    for (int i = 0; i < groups; ++i) {
      const bool add = accumulate && accumulate[i];
      const int stream = i % kComputeStreams;
      if (counts[i]) {
        matmul(plan, counts[i], a[i], b[i], d[i], add ? 1.f : 0.f,
               streams[stream], workspaces[stream], workspace_bytes);
      } else if (plan.layout == GemmLayout::Wgrad && !add) {
        check(cudaMemsetAsync(d[i], 0, static_cast<size_t>(plan.n) * plan.k * sizeof(float), streams[stream]));
      }
    }
  }

  void require_replica_streams(int replicas) {
    if (replicas != static_cast<int>(replica_streams.size()))
      throw std::invalid_argument("Prepare independent replica streams before overlap");
  }

  void enqueue_replicas(GemmPlan& plan, int masters, int groups, const int* counts,
                        void* const* weights, void* const* inputs, void* const* outputs,
                        const uint64_t* flags, uint64_t generation) {
    for (int i = masters; i < groups; ++i) {
      if (!counts[i]) continue;
      const int replica = i - masters;
      const auto stream = replica_streams[replica];
      check(cudaStreamWaitEvent(stream, ready, 0));
      const auto status = wait_value(reinterpret_cast<CUstream>(stream),
          reinterpret_cast<CUdeviceptr>(flags + replica), generation, CU_STREAM_WAIT_VALUE_GEQ);
      if (status != CUDA_SUCCESS)
        throw std::runtime_error("cuStreamWaitValue64 status " + std::to_string(status));
      matmul(plan, counts[i], weights[i], inputs[i], outputs[i], 0.f, stream,
             replica_workspaces[replica], replica_workspace_bytes);
    }
  }

  void join_replicas(cudaStream_t caller, int masters, int groups, const int* counts) {
    for (int i = masters; i < groups; ++i) {
      if (!counts[i]) continue;
      const int replica = i - masters;
      check(cudaEventRecord(replica_done[replica], replica_streams[replica]));
      check(cudaStreamWaitEvent(caller, replica_done[replica], 0));
    }
  }

  void forward(int n, int k, int groups, const int* counts, void* const* weights,
               void* const* inputs, void* const* outputs, cudaStream_t caller,
               const uint64_t* flags, uint64_t generation, int masters) {
    std::lock_guard<std::mutex> lock(mutex);
    auto& plan = require_plan(GemmLayout::Forward, n, k);
    const int local_groups = flags ? masters : groups;
    if (flags) require_replica_streams(groups - masters);
    const int used = std::min(local_groups, kComputeStreams);
    begin(caller, used);
    enqueue(plan, local_groups, counts, weights, inputs, outputs, nullptr);
    if (flags) enqueue_replicas(plan, masters, groups, counts, weights, inputs, outputs, flags, generation);
    join(caller, used);
    if (flags) join_replicas(caller, masters, groups, counts);
  }

  void backward(int n, int k, int groups, const int* counts, void* const* weights,
                void* const* inputs, void* const* dy, void* const* dx, void* const* grads,
                cudaStream_t caller, const int* accumulate,
                const uint64_t* flags, uint64_t generation, int masters) {
    std::lock_guard<std::mutex> lock(mutex);
    auto* dgrad = dx ? &require_plan(GemmLayout::Dgrad, n, k) : nullptr;
    auto& wgrad = require_plan(GemmLayout::Wgrad, n, k);
    const bool wait_for_replicas = dgrad && flags;
    if (wait_for_replicas) require_replica_streams(groups - masters);
    const int used = std::min(groups, kComputeStreams);
    begin(caller, used);
    if (dgrad) enqueue(*dgrad, wait_for_replicas ? masters : groups, counts, weights, dy, dx, nullptr);
    // Both master and replica wgrad can run while replica weights are in flight.
    enqueue(wgrad, groups, counts, inputs, dy, grads, accumulate);
    if (wait_for_replicas)
      enqueue_replicas(*dgrad, masters, groups, counts, weights, dy, dx, flags, generation);
    join(caller, used);
    if (wait_for_replicas) join_replicas(caller, masters, groups, counts);
  }
};
}  // namespace

extern "C" {
const char* infiepflow_gemm_error() { return error.c_str(); }

void* infiepflow_gemm_create(int device, int max_expert_tokens, size_t bytes, const char* cache_dir) {
  try {
    auto context = std::make_unique<GemmContext>(device, max_expert_tokens, bytes, cache_dir);
    context->initialize();
    return context.release();
  } catch (const std::exception& e) { error = e.what(); return nullptr; }
}

int infiepflow_gemm_prepare(void* ctx, int layout, int n, int k) {
  try { static_cast<GemmContext*>(ctx)->prepare(layout, n, k); return 0; }
  catch (const std::exception& e) { error = e.what(); return -1; }
}

int infiepflow_gemm_prepare_replicas(void* ctx, int count) {
  try { static_cast<GemmContext*>(ctx)->prepare_replicas(count); return 0; }
  catch (const std::exception& e) { error = e.what(); return -1; }
}

int infiepflow_gemm_bind_linear(void* ctx, int device, int max_expert_tokens, int n, int k) {
  try { static_cast<GemmContext*>(ctx)->bind_linear(device, max_expert_tokens, n, k); return 0; }
  catch (const std::exception& e) { error = e.what(); return -1; }
}

int infiepflow_gemm_run_forward(void* ctx, int n, int k, int groups, const int* counts,
                              void* const* weights, void* const* inputs, void* const* outputs,
                              void* stream, const uint64_t* flags, uint64_t generation, int masters) {
  auto& context = *static_cast<GemmContext*>(ctx);
  try {
    context.forward(n, k, groups, counts, weights, inputs, outputs,
                    static_cast<cudaStream_t>(stream), flags, generation, masters);
    return 0;
  } catch (const std::exception& e) {
    std::lock_guard<std::mutex> lock(context.mutex);
    context.synchronize_workers(flags != nullptr);
    error = e.what();
    return -1;
  }
}

int infiepflow_gemm_run_backward(void* ctx, int n, int k, int groups, const int* counts,
                               void* const* weights, void* const* inputs, void* const* dy,
                               void* const* dx, void* const* grads, void* stream, const int* accumulate,
                               const uint64_t* flags, uint64_t generation, int masters) {
  auto& context = *static_cast<GemmContext*>(ctx);
  try {
    context.backward(n, k, groups, counts, weights, inputs, dy, dx, grads,
                     static_cast<cudaStream_t>(stream), accumulate, flags, generation, masters);
    return 0;
  } catch (const std::exception& e) {
    std::lock_guard<std::mutex> lock(context.mutex);
    context.synchronize_workers(flags != nullptr);
    error = e.what();
    return -1;
  }
}

void infiepflow_gemm_destroy(void* ctx) { delete static_cast<GemmContext*>(ctx); }
}
