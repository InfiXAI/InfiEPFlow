#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cub/block/block_radix_sort.cuh>
#include <algorithm>
#include <cstddef>
#include "schedule.cuh"

namespace infiepflow::overlap {
namespace {
template <int Threads>
using BlockSort = cub::BlockRadixSort<std::uint64_t, Threads, 1, int>;

struct Job {
  int source_rank, destination_rank, expert, replica_slot;
};

template <typename T>
__device__ T* take_storage(unsigned char*& storage, int count) {
  auto* array = reinterpret_cast<T*>(storage);
  storage += count * sizeof(T);
  return array;
}

__host__ __device__ constexpr int round_words(int capacity) {
  return (capacity + 31) / 32;
}

struct RankCredits {
  std::uint32_t* occupied;
  int* previous;
  int words;

  __device__ RankCredits(unsigned char*& storage, int ranks, int round_words)
      : occupied(take_storage<std::uint32_t>(storage, ranks * kCreditsPerRank * round_words)),
        previous(take_storage<int>(storage, ranks * kCreditsPerRank)), words(round_words) {}

  __device__ std::uint32_t full_rounds(int rank, int word) const {
    std::uint32_t full = ~std::uint32_t{0};
    for (int lane = 0; lane < kCreditsPerRank; ++lane)
      full &= occupied[(rank * kCreditsPerRank + lane) * words + word];
    return full;
  }

  __device__ int reserve(int rank, int round) {
    const auto bit = std::uint32_t{1} << (round % 32);
    const int word = round / 32;
    auto* first = occupied + rank * kCreditsPerRank * words + word;
    int lane = 0;
    while (first[lane * words] & bit) ++lane;
    first[lane * words] |= bit;
    return lane;
  }
};

struct ScheduleWorkspace {
  RankCredits send, recv;
  int *round, *round_counts, *round_offsets, *priority;
  std::uint8_t *send_lane, *recv_lane;

  __device__ ScheduleWorkspace(unsigned char* storage, int ranks, int capacity)
      : send(storage, ranks, round_words(capacity)), recv(storage, ranks, round_words(capacity)),
        round(take_storage<int>(storage, capacity)), round_counts(take_storage<int>(storage, capacity)),
        round_offsets(take_storage<int>(storage, capacity)), priority(take_storage<int>(storage, capacity)),
        send_lane(take_storage<std::uint8_t>(storage, capacity)),
        recv_lane(take_storage<std::uint8_t>(storage, capacity)) {}

  static constexpr std::size_t bytes(int ranks, int capacity) {
    const auto credits = 2 * ranks * kCreditsPerRank * (round_words(capacity) * sizeof(std::uint32_t) + sizeof(int));
    return credits + capacity * (4 * sizeof(int) + 2 * sizeof(std::uint8_t));
  }
};

__device__ int assign_rounds(const Job* jobs, int count, int capacity, ScheduleWorkspace& ws, CopyTask* tasks) {
  int rounds = 0;
  for (int i = 0; i < count; ++i) {
    const Job& job = jobs[i];
    int word = 0;
    std::uint32_t available = 0;
    for (; word < ws.send.words; ++word) {
      available = ~(ws.send.full_rounds(job.source_rank, word) |
                    ws.recv.full_rounds(job.destination_rank, word));
      if (available) break;
    }
    if (word == ws.send.words) return -1;
    const int round = word * 32 + __ffs(static_cast<int>(available)) - 1;
    if (round >= capacity) return -1;
    ws.round[i] = round;
    ws.send_lane[i] = ws.send.reserve(job.source_rank, round);
    ws.recv_lane[i] = ws.recv.reserve(job.destination_rank, round);
    ++ws.round_counts[round];
    rounds = max(rounds, round + 1);
  }

  int offset = 0;
  for (int round = 0; round < rounds; ++round) {
    ws.round_offsets[round] = offset;
    offset += ws.round_counts[round];
  }
  for (int i = 0; i < count; ++i) ws.priority[ws.round_offsets[ws.round[i]]++] = i;

  for (int i = 0; i < count; ++i) {
    const int priority = ws.priority[i];
    const Job& job = jobs[priority];
    int& send_pred = ws.send.previous[job.source_rank * kCreditsPerRank + ws.send_lane[priority]];
    int& recv_pred = ws.recv.previous[job.destination_rank * kCreditsPerRank + ws.recv_lane[priority]];
    const std::uint32_t dest_bit = std::uint32_t{1} << job.destination_rank;
    const std::uint32_t src_bit = std::uint32_t{1} << job.source_rank;
    tasks[i] = {job.source_rank, job.destination_rank, job.expert, job.replica_slot,
                send_pred, recv_pred, src_bit | dest_bit};
    if (send_pred >= 0) tasks[send_pred].notify_ranks |= dest_bit;
    if (recv_pred >= 0) tasks[recv_pred].notify_ranks |= dest_bit;
    send_pred = recv_pred = i;
  }
  return rounds;
}

// reverse/counts: [ranks, masters + replicas], tasks: [ranks * replicas, 7].
// Tail rows past control[0] are outside the schedule.
template <int Threads>
__global__ void build_schedule(const int* reverse, const int* counts, CopyTask* tasks,
    int* control, int* owners, int ranks, int experts, int replicas) {
  using Sort = BlockSort<Threads>;
  using SortStorage = typename Sort::TempStorage;
  extern __shared__ __align__(16) unsigned char storage[];
  __shared__ int error, active;
  const int tid = threadIdx.x;
  const int masters = experts / ranks, slots = masters + replicas, capacity = ranks * replicas;
  if (tid == 0) { error = 0; active = 0; }
  for (int i = tid; i < 2 * experts; i += Threads) owners[i] = -1;
  __syncthreads();
  for (int i = tid; i < ranks * slots; i += Threads) {
    const int rank = i / slots, slot = i % slots, expert = reverse[i];
    if (counts[i] < 0 || expert < -1 || expert >= experts ||
        (expert == -1 && (slot < masters || counts[i] > 0))) {
      atomicExch(&error, -1);
    } else if (slot < masters) {
      if (atomicCAS(owners + 2 * expert, -1, rank) == -1) owners[2 * expert + 1] = slot;
      else atomicExch(&error, -1);
    }
  }
  __syncthreads();
  if (error) {
    if (tid == 0) { control[0] = 0; control[1] = 0; control[2] = error; }
    asm volatile("trap;");
    return;
  }

  std::uint64_t keys[1] = {0};
  int values[1] = {tid};
  if (tid < capacity) {
    const int destination = tid / replicas, slot = tid % replicas;
    const int index = destination * slots + masters + slot;
    const int expert = reverse[index], tokens = counts[index];
    if (tokens > 0) {
      const int source = owners[2 * expert];
      // Descending token count, then ascending source, destination, expert and slot.
      const std::uint32_t tie = (std::uint32_t(kMaxRanks - 1 - source) << 27) |
          (std::uint32_t(kMaxRanks - 1 - destination) << 22) |
          (std::uint32_t(kMaxExperts - 1 - expert) << 8) |
          std::uint32_t(kMaxReplicaSlotsPerRank - 1 - slot);
      keys[0] = (std::uint64_t(tokens) << 32) | tie;
      atomicAdd(&active, 1);
    }
  }
  __syncthreads();
  if (active == 0) {
    if (tid == 0) control[0] = control[1] = control[2] = 0;
    return;
  }
  auto* jobs = reinterpret_cast<Job*>(storage);
  // The schedule workspace reuses the sort scratch after the block synchronizes.
  auto* workspace_storage = reinterpret_cast<unsigned char*>(jobs + capacity);
  Sort(*reinterpret_cast<SortStorage*>(workspace_storage)).SortDescending(keys, values);
  if (tid < active) {
    const int destination = values[0] / replicas, slot = values[0] % replicas;
    const int expert = reverse[destination * slots + masters + slot];
    jobs[tid] = {owners[2 * expert], destination, expert, slot};
  }
  __syncthreads();

  ScheduleWorkspace ws(workspace_storage, ranks, capacity);
  for (int i = tid; i < ranks * kCreditsPerRank; i += Threads) {
    ws.send.previous[i] = ws.recv.previous[i] = -1;
    for (int word = 0; word < ws.send.words; ++word) {
      const int index = i * ws.send.words + word;
      ws.send.occupied[index] = ws.recv.occupied[index] = 0;
    }
  }
  if (tid < capacity) ws.round_counts[tid] = 0;
  __syncthreads();
  if (tid == 0) {
    const int rounds = assign_rounds(jobs, active, capacity, ws, tasks);
    control[0] = active;
    control[1] = rounds;
    control[2] = rounds >= 0 ? 0 : rounds;
    if (rounds < 0) asm volatile("trap;");
  }
}

template <int Threads>
void launch_schedule(const torch::Tensor& reverse, const torch::Tensor& counts, torch::Tensor& tasks,
                     torch::Tensor& control, torch::Tensor& owners, int ranks, int experts, int replicas) {
  using SortStorage = typename BlockSort<Threads>::TempStorage;
  static_assert(alignof(SortStorage) <= 16 && sizeof(Job) % alignof(SortStorage) == 0);
  constexpr std::size_t max_workspace = std::max(sizeof(SortStorage), ScheduleWorkspace::bytes(kMaxRanks, Threads));
  static_assert(sizeof(Job) * Threads + max_workspace + 2 * sizeof(int) <= 48 * 1024);
  const int capacity = ranks * replicas;
  const auto bytes = sizeof(Job) * capacity + std::max(sizeof(SortStorage), ScheduleWorkspace::bytes(ranks, capacity));
  build_schedule<Threads><<<1, Threads, bytes, at::cuda::getCurrentCUDAStream()>>>(
      reverse.data_ptr<int>(), counts.data_ptr<int>(), reinterpret_cast<CopyTask*>(tasks.data_ptr<int>()),
      control.data_ptr<int>(), owners.data_ptr<int>(), ranks, experts, replicas);
}

void schedule(torch::Tensor reverse, torch::Tensor counts, torch::Tensor tasks,
              torch::Tensor control, torch::Tensor owners, int ranks, int experts, int replicas) {
  TORCH_CHECK(ranks >= 1 && ranks <= kMaxRanks && experts > 0 && experts <= kMaxExperts &&
              experts % ranks == 0 && replicas >= 0 && replicas <= experts / ranks &&
              replicas <= kMaxReplicaSlotsPerRank && ranks * replicas <= kMaxWeightJobs,
              "Invalid weight schedule geometry");
  for (const auto& tensor : {reverse, counts, tasks, control, owners})
    TORCH_CHECK(tensor.is_cuda() && tensor.is_contiguous() &&
                tensor.scalar_type() == torch::kInt32 && tensor.device() == reverse.device(),
                "Schedule tensors must be contiguous CUDA int32 on one device");
  TORCH_CHECK(reverse.numel() == experts + ranks * replicas && counts.numel() == reverse.numel() &&
              tasks.dim() == 2 && tasks.size(0) == ranks * replicas && tasks.size(1) == kTaskColumns &&
              control.numel() == 3 && owners.dim() == 2 && owners.size(0) == experts && owners.size(1) == 2,
              "Invalid weight schedule buffers");
  const c10::cuda::CUDAGuard guard(reverse.device());
  if (ranks * replicas <= 256) {
    launch_schedule<256>(reverse, counts, tasks, control, owners, ranks, experts, replicas);
  } else {
    launch_schedule<512>(reverse, counts, tasks, control, owners, ranks, experts, replicas);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace
}  // namespace infiepflow::overlap

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.attr("task_columns") = infiepflow::overlap::kTaskColumns;
  module.attr("credits_per_rank") = infiepflow::overlap::kCreditsPerRank;
  module.def("schedule", &infiepflow::overlap::schedule);
}
