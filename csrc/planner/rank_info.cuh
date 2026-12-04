#pragma once

#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cub/block/block_scan.cuh>
#include <algorithm>
#include "metadata_window.cuh"

namespace infiepflow::planner {

__device__ __forceinline__ void count_pairs_pipelined(
    const int* routing, int* count_packet, int topk, int experts) {
  const unsigned active = __activemask();
  const int lane = threadIdx.x % 32;
  int ids[32];
  for (int k = 0; k < topk; ++k) ids[k] = routing[k];
  for (int a = 0; a < topk; ++a) {
    int b = a + 1;
    for (; b + 1 < topk; b += 2) {
      const int key0 = ids[a] != ids[b] ? pair_offset(ids[a], ids[b], experts) : -1;
      const int key1 = ids[a] != ids[b + 1] ? pair_offset(ids[a], ids[b + 1], experts) : -1;
      unsigned peers0 = __match_any_sync(active, key0);
      unsigned peers1 = __match_any_sync(active, key1);
      // Keep both MATCH results scheduled ahead of their leader calculations.
      asm volatile("" : "+r"(peers0), "+r"(peers1));
      if (key0 >= 0 && lane == __ffs(peers0) - 1)
        atomicAdd(count_packet + key0, __popc(peers0));
      if (key1 >= 0 && lane == __ffs(peers1) - 1)
        atomicAdd(count_packet + key1, __popc(peers1));
    }
    if (b < topk) {
      const int key = ids[a] != ids[b] ? pair_offset(ids[a], ids[b], experts) : -1;
      const unsigned peers = __match_any_sync(active, key);
      if (key >= 0 && lane == __ffs(peers) - 1)
        atomicAdd(count_packet + key, __popc(peers));
    }
  }
}

constexpr int kRankInfoTokens = 64;

// Input
//   logical [tokens, topk] int64, expert IDs in the source rank's routing order.
// Outputs
//   count_packet [E + E * (E - 1) / 2] int32
//     The first E entries count edges per expert. The remaining entries count
//     token co-occurrences for pairs (a, b) with a < b, ordered by a then b.
//   order [tokens, topk] int32
//     Each entry is the edge's zero-based position among edges to the same
//     expert in the source rank's input order.
// Workspace
//   partial [gridDim.x, E] int32, tile counts overwritten by tile start offsets.
__device__ __noinline__ void collect_rank_info(const int64_t* logical, int* partial,
    int* order, int* count_packet, int tokens, int topk, PlannerGeometry geometry) {
  const int E = geometry.experts;
  const int tile_edges = kRankInfoTokens * topk;
  const int edges = tokens * topk, tid = threadIdx.x;
  auto grid = cooperative_groups::this_grid();
  extern __shared__ int storage[];
  int* hist = storage;
  int* warp_hist = hist + E;
  int* routing = warp_hist + 8 * E;
  int* tile_expert_order = routing + tile_edges;
  using Scan = cub::BlockScan<int, T>;
  __shared__ typename Scan::TempStorage temp;
  __shared__ int carry;

  // Reset the shared row on every graph replay.
  for (int i = blockIdx.x * T + tid; i < geometry.pair_packet_size(); i += gridDim.x * T)
    count_packet[i] = 0;
  grid.sync();

  const int edges_per_round = gridDim.x * tile_edges;
  for (int round_edge_begin = 0; round_edge_begin < edges; round_edge_begin += edges_per_round) {
    const int tile_edge_begin = round_edge_begin + blockIdx.x * tile_edges;
    for (int e = tid; e < E; e += T) hist[e] = 0;
    for (int i = tid; i < tile_edges; i += T)
      routing[i] = tile_edge_begin + i < edges ? int(logical[tile_edge_begin + i]) : E;
    __syncthreads();

    for (int offset = 0; offset < tile_edges; offset += T) {
      const int i = offset + tid, e = i < tile_edges ? routing[i] : E;
      const int count_before_chunk = e < E ? hist[e] : 0;
      for (int j = tid; j < 8 * E; j += T) warp_hist[j] = 0;
      __syncthreads();
      const unsigned peers = __match_any_sync(0xffffffffu, e);
      const int warp = tid / 32, leader = __ffs(peers) - 1;
      if (e < E && tid % 32 == leader) {
        warp_hist[warp * E + e] = __popc(peers);
        atomicAdd(hist + e, __popc(peers));
      }
      __syncthreads();
      if (e < E) {
        int n = count_before_chunk + __popc(peers & ((1u << (tid % 32)) - 1));
        for (int w = 0; w < warp; ++w) n += warp_hist[w * E + e];
        tile_expert_order[i] = n;
      }
      __syncthreads();
    }
    for (int e = tid; e < E; e += T)
      partial[blockIdx.x * E + e] = hist[e];
    grid.sync();

    if (gridDim.x <= 32) {
      const int lane = tid % 32, warp = tid / 32;
      for (int e = blockIdx.x * 8 + warp; e < E; e += gridDim.x * 8) {
        const int count = lane < int(gridDim.x) ? partial[lane * E + e] : 0;
        int sum = count;
        #pragma unroll
        for (int offset = 1; offset < 32; offset *= 2) {
          const int previous = __shfl_up_sync(0xffffffffu, sum, offset);
          if (lane >= offset) sum += previous;
        }
        const int base = count_packet[e];
        const int total = __shfl_sync(0xffffffffu, sum, 31);
        if (lane < int(gridDim.x)) partial[lane * E + e] = base + sum - count;
        __syncwarp();
        if (lane == 0) count_packet[e] = base + total;
      }
    } else {
      for (int e = blockIdx.x; e < E; e += gridDim.x) {
        if (tid == 0) carry = count_packet[e];
        __syncthreads();
        for (int base = 0; base < int(gridDim.x); base += T * 4) {
          int values[4], block_offsets[4], total;
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int b = base + tid * 4 + j;
            values[j] = b < int(gridDim.x) ? partial[b * E + e] : 0;
          }
          Scan(temp).ExclusiveSum(values, block_offsets, total);
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int b = base + tid * 4 + j;
            if (b < int(gridDim.x)) partial[b * E + e] = carry + block_offsets[j];
          }
          __syncthreads();
          if (tid == 0) carry += total;
          __syncthreads();
        }
        if (tid == 0) count_packet[e] = carry;
        __syncthreads();
      }
    }
    grid.sync();

    for (int e = tid; e < E; e += T) hist[e] = partial[blockIdx.x * E + e];
    __syncthreads();
    for (int i = tid; i < tile_edges; i += T)
      if (tile_edge_begin + i < edges)
        order[tile_edge_begin + i] = hist[routing[i]] + tile_expert_order[i];

    for (int token = tile_edge_begin / topk + tid;
         token < tokens && token * topk < tile_edge_begin + tile_edges; token += T)
      count_pairs_pipelined(routing + token * topk - tile_edge_begin, count_packet, topk, E);
    if (round_edge_begin + edges_per_round < edges) grid.sync();
  }
}

struct RankInfoBuffers {
  const int64_t* logical;
  int* partial;
  int* order;
  int* count_packet;
  int* counts;
  int* pair_counts;
  int* next_window_row;
  size_t first_row_offset;
};

__device__ void gather_rank_info(const RankInfoBuffers& buffers, const WindowView& window,
                                const int* local_packet, size_t row_offset, PlannerGeometry geometry) {
  const int R = geometry.ranks, E = geometry.experts;
  const int thread = blockIdx.x * T + threadIdx.x, stride = gridDim.x * T;
  // Expert counts are multiples of 32, so each packet contains whole int4s.
  for (int i = thread; i < geometry.pair_packet_size() / 4; i += stride)
    reinterpret_cast<int4*>(buffers.count_packet)[i] = reinterpret_cast<const int4*>(local_packet)[i];
  for (int i = thread; i < R * E; i += stride)
    buffers.counts[i] = window.row(i / E, row_offset)[i % E];
  for (int i = thread; i < E * E; i += stride) {
    const int a = i / E, b = i % E;
    if (a > b) continue;
    int total = 0;
    if (a < b) {
      const int offset = pair_offset(a, b, E);
      #pragma unroll
      for (int source = 0; source < kMaxRanks; ++source) {
        if (source >= R) break;
        total += window.row(source, row_offset)[offset];
      }
      buffers.pair_counts[b * E + a] = total;
    }
    buffers.pair_counts[i] = total;
  }
}

// Outputs local order and count_packet plus counts [R, E] and symmetric
// pair_counts [E, E] across the EP ranks.
__global__ void get_rank_info_kernel(
    RankInfoBuffers buffers, int tokens, int topk, PlannerGeometry geometry, WindowView window) {
  const int row = *buffers.next_window_row;
  const size_t row_offset = buffers.first_row_offset + size_t(row) * geometry.pair_packet_size() * sizeof(int);
  int* local_packet = window.local_row(row_offset);
  collect_rank_info(buffers.logical, buffers.partial, buffers.order, local_packet, tokens, topk, geometry);
  auto grid = cooperative_groups::this_grid();
  // Finish all local writes before publishing the row to peers.
  grid.sync();

  if (blockIdx.x == 0) {
    const ncclCoopCta coop{};
    ncclLsaBarrierSession<ncclCoopCta> lsa(coop, window.comm, ncclTeamTagLsa(), 0);
    lsa.sync(coop, cuda::memory_order_acq_rel);
    // Before a rank reuses this row, the next call's publish barrier has
    // required every peer to finish this call's reads.
    if (threadIdx.x == 0) *buffers.next_window_row = row ^ 1;
  }
  // CTA zero has acquired the peer rows. The rest of the grid can now read them.
  grid.sync();
  gather_rank_info(buffers, window, local_packet, row_offset, geometry);
}

struct RankInfoLaunchConfig {
  int blocks = 0;
  int shared_bytes = 0;
};

// Query once during workspace initialization, outside capture and replay.
inline cudaError_t configure_rank_info(
    int tokens, int topk, PlannerGeometry geometry, RankInfoLaunchConfig* config) {
  int device, supported, sms, active;
  cudaError_t error;
  if ((error = cudaGetDevice(&device)) != cudaSuccess) return error;
  if ((error = cudaDeviceGetAttribute(&supported, cudaDevAttrCooperativeLaunch, device)) != cudaSuccess)
    return error;
  if (!supported) return cudaErrorNotSupported;
  if ((error = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device)) != cudaSuccess)
    return error;
  config->shared_bytes = (9 * geometry.experts + 2 * kRankInfoTokens * topk) * sizeof(int);
  cudaFuncAttributes attrs{};
  if ((error = cudaFuncGetAttributes(&attrs, get_rank_info_kernel)) != cudaSuccess) return error;
  if (attrs.sharedSizeBytes + config->shared_bytes > 48 * 1024) {
    // A device's function attribute is shared by workspaces of every size.
    constexpr int maximum = (9 * kMaxExperts + 2 * kRankInfoTokens * 32) * sizeof(int);
    error = cudaFuncSetAttribute(get_rank_info_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize, maximum);
    if (error != cudaSuccess) return error;
  }
  error = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &active, get_rank_info_kernel, T, config->shared_bytes);
  if (error != cudaSuccess) return error;
  if (!active) return cudaErrorLaunchOutOfResources;
  config->blocks = std::min((tokens + kRankInfoTokens - 1) / kRankInfoTokens, active * sms);
  return cudaSuccess;
}

inline cudaError_t launch_rank_info(const RankInfoLaunchConfig& config,
    RankInfoBuffers buffers, int tokens, int topk, PlannerGeometry geometry, WindowView window,
    cudaStream_t stream) {
  void* arguments[] = {&buffers, &tokens, &topk, &geometry, &window};
  return cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(get_rank_info_kernel),
      config.blocks, T, arguments, config.shared_bytes, stream);
}

}  // namespace infiepflow::planner
