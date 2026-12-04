#pragma once

#include <algorithm>
#include <cooperative_groups.h>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include "../common/exception.cuh"
#include "metadata_window.cuh"

namespace infiepflow::planner::repair {
constexpr int kThreads = T;

// Warp peers publishing the same slot issue one shared atomic.
__device__ void count_published_slot(int slot, int slots, int* histogram) {
  const unsigned peers = __match_any_sync(__activemask(), slot);
  if (slot >= 0 && slot < slots && int(threadIdx.x % 32) == __ffs(peers) - 1)
    atomicAdd(histogram + slot, __popc(peers));
}

// Intersect each expert's compatible cover subsets to find a cover for the token.
// Reserve at most one correction per token so all advertised capacities
// can be consumed together without invalidating any other token's offer.
namespace token_cover {
constexpr int kCoverVariants = 8;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxRankBits = 3;
constexpr unsigned kFullWarp = 0xffffffffu;
constexpr int kOfferKinds = 5; // remote singleton, silent singleton, doublet, triplet, quartet

__host__ __device__ constexpr int cover_count(PlannerGeometry geometry) {
  return 1 << (geometry.ranks - 1);
}

__host__ __device__ constexpr int cover_words(PlannerGeometry geometry) {
  return (cover_count(geometry) + 31) / 32;
}

__host__ __device__ constexpr int offer_bins(PlannerGeometry geometry) {
  return geometry.ranks * geometry.ranks * kOfferKinds;
}

__host__ __device__ constexpr int delta_fields(PlannerGeometry geometry) {
  return 2 * geometry.ranks + 1;
}

// One LSA row holds offer counts, per-rank compute and receive deltas, and the source send delta.
__host__ __device__ constexpr int proposal_fields(PlannerGeometry geometry) {
  return offer_bins(geometry) + delta_fields(geometry);
}

constexpr PlannerGeometry kMaxGeometry{kMaxRanks, kMaxExperts};
constexpr int kMaxCoverWords = cover_words(kMaxGeometry);
constexpr int kMaxPacketFields = proposal_fields(kMaxGeometry) - 1;
constexpr int kProposalFieldsPerThread = (kMaxPacketFields + kThreads - 1) / kThreads;

inline size_t shared_bytes(PlannerGeometry geometry) {
  const int ranks = geometry.ranks, bins = offer_bins(geometry);
  const int packet_fields = proposal_fields(geometry) - 1;
  const int tables = geometry.experts + cover_count(geometry) + ranks * cover_words(geometry);
  const int proposals = kWarps * bins + delta_fields(geometry);
  const int quotas = (ranks + 1) * packet_fields + 2 * bins + 3 * ranks + 1;
  const int histogram = 2 * geometry.experts;
  return sizeof(int) * std::max({tables, proposals, quotas, histogram});
}

__device__ unsigned mix(unsigned x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  return x * 0x846ca68bu;
}

__device__ void build_tables(int variant, const int* reverse, const int* endpoints, const int* selected,
    int* slots, int* live, ulonglong2* covers, int* menu, int source, PlannerGeometry geometry,
    unsigned slot_rank_multiplier, int* shared) {
  const int ranks = geometry.ranks, experts = geometry.experts;
  const int subsets = cover_count(geometry), words = cover_words(geometry);
  const unsigned rank_mask = (1u << ranks) - 1;
  auto* masks = reinterpret_cast<unsigned*>(shared);
  unsigned* sorted = masks + experts;
  unsigned* rank_bits = sorted + subsets;
  const int thread = threadIdx.x;
  for (int e = thread; e < experts; e += blockDim.x) masks[e] = 0;
  if (variant == 0)
    for (int i = thread; i < ranks * experts; i += blockDim.x) slots[i] = -1;
  __syncthreads();
  for (int i = thread; i < 2 * experts; i += blockDim.x) {
    const int e = reverse[i];
    if (e >= 0) {
      const int r = __umulhi(i, slot_rank_multiplier);
      atomicOr(masks + e, 1u << r);
      if (!variant) slots[r * experts + e] = i;
    }
  }
  unsigned key = 0;
  if (thread < subsets) {
    int remote = ((thread >> source) << (source + 1)) | (thread & ((1 << source) - 1));
    int winner = *selected, cost = 0;
    if (winner >= 0) {
      const int* recv = endpoints + winner * geometry.endpoint_fields() + geometry.local_receive_offset();
      int peak = 1;
      for (int rank = 0; rank < ranks; ++rank) peak = max(peak, recv[rank]);
      for (int rank = 0; rank < ranks; ++rank) {
        if (!(remote & (1 << rank))) continue;
        const unsigned jitter = mix((variant * ranks + source) * 257u + rank * 31u) & 63u;
        cost += (recv[rank] * 512ll) / peak + jitter;
      }
    }
    key = (__popc(remote) << 23) | (cost << 8) | remote;
  }
  for (int width = 2; width <= subsets; width *= 2) {
    for (int stride = width / 2; stride; stride /= 2) {
      unsigned other;
      if (stride >= 32) {
        if (thread < subsets) sorted[thread] = key;
        __syncthreads();
        if (thread < subsets) other = sorted[thread ^ stride];
        __syncthreads();
      } else {
        other = __shfl_xor_sync(kFullWarp, key, stride);
      }
      if (thread < subsets) {
        const bool low = ((thread & width) == 0) == ((thread & stride) == 0);
        key = low ? min(key, other) : max(key, other);
      }
    }
  }
  if (thread < subsets) {
    const unsigned cover_warp = kFullWarp >> (32 - min(subsets, 32));
    const int cover = (key & rank_mask) | (1u << source);
    menu[variant * subsets + thread] = cover;
    for (int rank = 0; rank < ranks; ++rank) {
      const unsigned bits = __ballot_sync(cover_warp, cover & (1 << rank));
      if (thread % 32 == 0) rank_bits[rank * words + thread / 32] = bits;
    }
  }
  __syncthreads();
  for (int expert = thread; expert < experts; expert += blockDim.x) {
    unsigned live_ranks = masks[expert], word[kMaxCoverWords] = {};
    if (variant == 0) live[expert] = live_ranks;
    for (; live_ranks; live_ranks &= live_ranks - 1) {
      const int rank = __ffs(live_ranks) - 1;
      #pragma unroll
      for (int w = 0; w < kMaxCoverWords; ++w) {
        if (w < words) word[w] |= rank_bits[rank * words + w];
      }
    }
    covers[variant * experts + expert] = make_ulonglong2(
        word[0] | (uint64_t(word[1]) << 32), word[2] | (uint64_t(word[3]) << 32));
  }
}

// Each token gets a cover mask and an offer with its order within the tile and bin.
// proposal_row holds offer counts summed over tiles, followed by endpoint deltas.
__device__ void propose(int tile, const int64_t* logical, const int64_t* original,
    const int* selected, const int* live, const ulonglong2* covers, const int* menu,
    uint8_t* cover_mask, int* proposals, int* offer_order, int* edge_masks,
    int* tile_counts, int* proposal_row, int tokens, int topk, int source, PlannerGeometry geometry,
    unsigned slot_rank_multiplier, int* shared) {
  const int ranks = geometry.ranks, rank_pairs = ranks * ranks;
  const int subsets = cover_count(geometry), bins = offer_bins(geometry), deltas = delta_fields(geometry);
  const unsigned rank_mask = (1u << ranks) - 1;
  int* warp_counts = shared;
  int* delta = warp_counts + kWarps * bins;
  const int thread = threadIdx.x, token = tile * kThreads + thread;
  const int lane = thread % 32, warp = thread / 32;
  for (int i = thread; i < kWarps * bins; i += kThreads) warp_counts[i] = 0;
  if (thread < deltas) delta[thread] = 0;
  __syncthreads();

  int offer = bins;
  unsigned move_mask = 0;
  if (token < tokens && *selected >= 0) {
    const int variant = (token ^ (token >> 7)) & (kCoverVariants - 1);
    const int base = token * topk;
    const unsigned remote_ranks = ~(1u << source);
    const auto* variant_covers = covers + variant * geometry.experts;
    unsigned original_ranks = 0, visited = 0, twice = 0;
    unsigned long long lo = ~0ull, hi = ~0ull;
    for (int edge = 0; edge < topk; ++edge) {
      const int expert = logical[base + edge];
      const int rank = __umulhi(unsigned(original[base + edge]), slot_rank_multiplier);
      const auto options = variant_covers[expert];
      lo &= options.x;
      if (subsets > 64) hi &= options.y;
      original_ranks |= 1u << rank;
    }
    int choice = __ffsll(lo) - 1;
    if (subsets > 64 && !lo) choice = 64 + __ffsll(hi) - 1;
    const unsigned cover = menu[variant * subsets + choice];
    const bool change = __popc(cover & remote_ranks) < __popc(original_ranks & remote_ranks);
    cover_mask[token] = change ? cover : 0;

    // Bit j in each plane stores one bit of edge j's destination rank.
    unsigned rank_planes[kMaxRankBits] = {};
    // Each rank's field is the intersection of the live masks for its edges.
    uint64_t common = ~uint64_t(0);
    for (int edge = 0; edge < topk; ++edge) {
      int rank = __umulhi(unsigned(original[base + edge]), slot_rank_multiplier);
      const int expert = logical[base + edge];
      const unsigned live_ranks = live[expert];
      if (change && !(cover & (1u << rank))) {
        const int dest = __ffs(live_ranks & cover) - 1;
        atomicAdd(delta + rank, -1);
        atomicAdd(delta + dest, 1);
        rank = dest;
      }
      const unsigned bit = 1u << edge;
      #pragma unroll
      for (int plane = 0; plane < kMaxRankBits; ++plane)
        rank_planes[plane] |= (rank & (1 << plane)) ? bit : 0;
      common &= ~(uint64_t(rank_mask ^ live_ranks) << (ranks * rank));
      twice |= visited & (1u << rank);
      visited |= 1u << rank;
    }
    if (change) {
      const unsigned before = original_ranks & remote_ranks, after = visited & remote_ranks;
      for (unsigned changed = before ^ after; changed; changed &= changed - 1) {
        const int rank = __ffs(changed) - 1;
        atomicAdd(delta + ranks + rank, (after & (1u << rank)) ? 1 : -1);
      }
      atomicAdd(delta + 2 * ranks, int(__popc(after)) - int(__popc(before)));
    }

    const unsigned salt = mix(token + source * 97531u);
    int best = INT_MAX;
    const unsigned valid_edges = kFullWarp >> (32 - topk);
    // Move all edges on a remote rank together to keep the send count fixed.
    for (unsigned origins = visited & remote_ranks; origins; origins &= origins - 1) {
      const int from = __ffs(origins) - 1;
      unsigned rank_edges = valid_edges;
      #pragma unroll
      for (int plane = 0; plane < kMaxRankBits; ++plane)
        rank_edges &= (from & (1 << plane)) ? rank_planes[plane] : ~rank_planes[plane];
      const int count = __popc(rank_edges);
      if (count < 2 || count >= kOfferKinds) continue;
      const unsigned compatible = (common >> (ranks * from)) & rank_mask;
      for (unsigned dests = compatible & ~visited & remote_ranks; dests; dests &= dests - 1) {
        const int dest = __ffs(dests) - 1;
        const int score = (kOfferKinds - count) * 1024 + int(mix(salt ^ (from * ranks + dest)) & 1023u);
        if (score < best) {
          best = score;
          offer = count * rank_pairs + from * ranks + dest;
          move_mask = rank_edges;
        }
      }
    }
    if (offer == bins) {
      // A singleton must add and remove the same number of remote destinations.
      for (int edge = 0; edge < topk; ++edge) {
        const int expert = logical[base + edge];
        int from = 0;
        #pragma unroll
        for (int plane = 0; plane < kMaxRankBits; ++plane)
          from |= ((rank_planes[plane] >> edge) & 1u) << plane;
        for (unsigned dests = live[expert] & ~(1u << from); dests; dests &= dests - 1) {
          const int dest = __ffs(dests) - 1;
          const bool adds = dest != source && !(visited & (1u << dest));
          const bool drops = from != source && !(twice & (1u << from));
          if (adds != drops) continue;
          const int kind = drops ? 0 : 1;
          const int score = (1 - kind) * 1024 + int(mix(salt ^ (edge * 17 + dest)) & 1023u);
          if (score < best) {
            best = score;
            offer = kind * rank_pairs + from * ranks + dest;
            move_mask = 1u << edge;
          }
        }
      }
    }
    proposals[token] = offer;
    edge_masks[token] = int(move_mask);
  }

  const unsigned peers = __match_any_sync(kFullWarp, offer);
  if (offer < bins && lane == __ffs(peers) - 1)
    warp_counts[warp * bins + offer] = __popc(peers);
  __syncthreads();
  if (offer < bins) {
    int order = __popc(peers & ((1u << lane) - 1));
    for (int w = 0; w < warp; ++w) order += warp_counts[w * bins + offer];
    offer_order[token] = order;
  }
  for (int bin = thread; bin < bins; bin += kThreads) {
    int count = 0;
    for (int w = 0; w < kWarps; ++w) count += warp_counts[w * bins + bin];
    tile_counts[tile * bins + bin] = count;
    if (count) atomicAdd(proposal_row + bin, count);
  }
  if (thread < deltas && delta[thread])
    atomicAdd(proposal_row + bins + thread, delta[thread]);
}

// Replace each tile's count with the number of earlier offers in its bin.
__device__ void scan_offer_counts(int bin, int* tile_counts, int tiles, int bins) {
  const int lane = threadIdx.x % 32;
  int earlier = 0;
  for (int base = 0; base < tiles; base += 32) {
    const int tile = base + lane;
    const int count = tile < tiles ? tile_counts[tile * bins + bin] : 0;
    int sum = count;
    for (int offset = 1; offset < 32; offset *= 2) {
      const int previous = __shfl_up_sync(kFullWarp, sum, offset);
      if (lane >= offset) sum += previous;
    }
    if (tile < tiles) tile_counts[tile * bins + bin] = earlier + sum - count;
    earlier += __shfl_sync(kFullWarp, sum, 31);
  }
}

// Receive-flow arcs reverse the direction of the physical move.
// One lane per rank advances each BFS layer with a warp ballot.
template <bool receive_flow>
__device__ void augment_flow(int* debt, int* compute, int* remain, int* take, int ranks) {
  const unsigned lanes = (1u << ranks) - 1;
  const int rank_pairs = ranks * ranks;
  const int rank = threadIdx.x;
  int balance = debt[rank];
  int compute_delta = 0;
  if constexpr (receive_flow) compute_delta = compute[rank];

  // Each lane owns the incoming arcs for one rank in the flow graph.
  // An arc becomes unavailable once its residual capacity reaches zero.
  unsigned incoming = 0;
  for (int from = 0; from < ranks; ++from) {
    const int direction = receive_flow ? rank * ranks + from : from * ranks + rank;
    const int capacity = receive_flow
        ? remain[rank_pairs + direction] + remain[2 * rank_pairs + direction] : remain[direction];
    if (capacity > 0) incoming |= 1u << from;
  }

  for (;;) {
    unsigned frontier = __ballot_sync(lanes, balance > 0);
    const unsigned sinks = __ballot_sync(lanes, balance < 0);
    if (!frontier || !sinks) break;
    unsigned seen = frontier;
    int parent = rank;
    while (frontier && !(seen & sinks)) {
      const unsigned from = incoming & frontier;
      const bool discover = !(seen & (1u << rank)) && from;
      if (discover) parent = __ffs(from) - 1;
      frontier = __ballot_sync(lanes, discover);
      seen |= frontier;
    }
    if (!(seen & sinks)) break;

    const int end = __ffs(seen & sinks) - 1;
    int root = end;
    unsigned path = 0;
    for (;;) {
      const int from = __shfl_sync(lanes, parent, root);
      if (from == root) break;
      path |= 1u << root;
      root = from;
    }

    const bool on_path = path & (1u << rank);
    const int direction = receive_flow ? rank * ranks + parent : parent * ranks + rank;
    int limit = INT_MAX;
    if (on_path) limit = receive_flow
        ? remain[rank_pairs + direction] + remain[2 * rank_pairs + direction] : remain[direction];
    if (rank == end) limit = min(limit, -balance);
    if (rank == root) limit = balance;
    const int amount = __reduce_min_sync(lanes, limit);

    if (rank == root) balance -= amount;
    if (rank == end) balance += amount;

    if constexpr (receive_flow) {
      int moved = 0;
      if (on_path) {
        const int silent = min(amount, remain[rank_pairs + direction]);
        const int doublet = amount - silent;
        remain[rank_pairs + direction] -= silent;
        take[rank_pairs + direction] += silent;
        remain[2 * rank_pairs + direction] -= doublet;
        take[2 * rank_pairs + direction] += doublet;
        moved = silent + 2 * doublet;
        if (remain[rank_pairs + direction] + remain[2 * rank_pairs + direction] == 0)
          incoming &= ~(1u << parent);
      }
      // An augmenting path has at most one child per rank.
      const unsigned children = __reduce_or_sync(lanes, on_path ? unsigned(rank + 1) << (4 * parent) : 0);
      const int child = (children >> (4 * rank)) & 15;
      const int received = __shfl_sync(lanes, moved, child ? child - 1 : rank);
      compute_delta += (child ? received : 0) - moved;
    } else if (on_path) {
      remain[direction] -= amount;
      take[direction] += amount;
      if (remain[direction] == 0) incoming &= ~(1u << parent);
    }
  }
  debt[rank] = balance;
  if constexpr (receive_flow) compute[rank] = compute_delta;
}

// One warp loads one rank's proposals via LSA. All other CTAs can scan
// tile counts while this CTA restores the exact pre-repair rank loads.
__device__ void solve_repair_quotas(WindowView window, int source, const int* endpoints, const int* selected,
    int* local_take, int* published, PlannerGeometry geometry, int* shared) {
  static_assert(kWarps >= kMaxRanks);
  const int ranks = geometry.ranks, rank_pairs = ranks * ranks, bins = offer_bins(geometry);
  const int packet_fields = proposal_fields(geometry) - 1;
  // The offer counts and rank deltas fill whole int4 vectors at each supported EP size.
  const int packet_vectors = packet_fields / 4;
  auto* packets = reinterpret_cast<int4*>(shared);
  int* total = shared + ranks * packet_fields;
  int* remain = total + packet_fields;
  int* take = remain + bins;
  int* compute_delta = take + bins;
  int* recv_debt = compute_delta + ranks;
  int* send = recv_debt + ranks;
  int& accept = send[ranks];
  const int thread = threadIdx.x, winner = *selected;
  const int send_offset = geometry.local_send_offset(), receive_offset = geometry.local_receive_offset();
  const int* winning_endpoints = winner >= 0 ? endpoints + winner * geometry.endpoint_fields() : nullptr;
  int before_source[kProposalFieldsPerThread] = {}, local_count[kProposalFieldsPerThread] = {};
  const ncclCoopCta coop{};
  ncclLsaBarrierSession<ncclCoopCta> lsa(coop, window.comm, ncclTeamTagLsa(), 0);
  lsa.sync(coop, cuda::memory_order_acq_rel);

  const int peer = thread / 32, lane = thread % 32;
  if (peer < ranks) {
    const int* peer_row = window.row(peer);
    const auto* vectors = reinterpret_cast<const int4*>(peer_row);
    for (int i = lane; i < packet_vectors; i += 32) packets[peer * packet_vectors + i] = vectors[i];
    if (lane == 0)
      send[peer] = winner >= 0 ? winning_endpoints[send_offset + peer] + peer_row[packet_fields] : 0;
  }
  __syncthreads();
  #pragma unroll
  for (int i = 0; i < kProposalFieldsPerThread; ++i) {
    const int field = thread + i * kThreads;
    if (field >= packet_fields) continue;
    int sum = 0;
    for (int rank = 0; rank < ranks; ++rank) {
      const int value = shared[rank * packet_fields + field];
      if (rank == source) {
        before_source[i] = sum;
        local_count[i] = value;
      }
      sum += value;
    }
    total[field] = sum;
    if (field < bins) {
      remain[field] = sum;
      take[field] = 0;
    }
  }
  __syncthreads();

  if (thread == 0 && winner >= 0) {
    int peak_send = 0;
    for (int rank = 0; rank < ranks; ++rank) peak_send = max(peak_send, send[rank]);
    for (int rank = 0; rank < ranks; ++rank) {
      compute_delta[rank] = total[bins + rank];
      recv_debt[rank] = winning_endpoints[receive_offset + rank]
          + total[bins + ranks + rank] - compute_delta[rank] - peak_send;
    }
    // Triplets and quartets move two or three projected receive units at once.
    for (int count = kOfferKinds - 1; count >= 3; --count) {
      const int units = count - 1;
      for (int dest = 0; dest < ranks; ++dest) {
        for (int from = 0; from < ranks; ++from) {
          const int destination_debt = recv_debt[dest], source_debt = recv_debt[from];
          if (destination_debt <= 0 || source_debt >= 0) continue;
          const int bin = count * rank_pairs + from * ranks + dest;
          // Keep the capacities unsigned through division. The signed triplet
          // divide produced negative offer counts on SM90.
          const unsigned destination_capacity =
              (unsigned(destination_debt) + unsigned(units - 1)) / unsigned(units);
          const unsigned source_capacity = (0u - unsigned(source_debt)) / unsigned(units);
          const int use = min(remain[bin], int(min(destination_capacity, source_capacity)));
          recv_debt[dest] -= use * units;
          recv_debt[from] += use * units;
          compute_delta[dest] += use * count;
          compute_delta[from] -= use * count;
          remain[bin] -= use;
          take[bin] += use;
        }
      }
    }
  }
  __syncthreads();
  if (thread < ranks && winner >= 0) {
    augment_flow<true>(recv_debt, compute_delta, remain, take, ranks);
    __syncwarp((1u << ranks) - 1);
    augment_flow<false>(compute_delta, nullptr, remain, take, ranks);
  }
  __syncthreads();

  if (thread == 0 && winner >= 0) {
    int peak_send = 0;
    for (int rank = 0; rank < ranks; ++rank) peak_send = max(peak_send, send[rank]);
    int peak = peak_send, incumbent = 0;
    accept = 1;
    for (int rank = 0; rank < ranks; ++rank) {
      if (compute_delta[rank]) accept = 0;
      recv_debt[rank] += peak_send;
      peak = max(peak, recv_debt[rank]);
      incumbent = max(incumbent,
          max(winning_endpoints[send_offset + rank], winning_endpoints[receive_offset + rank]));
    }
    accept = accept && peak < incumbent;
  }
  if (thread == 0 && winner < 0) accept = 0;
  __syncthreads();
  #pragma unroll
  for (int i = 0; i < kProposalFieldsPerThread; ++i) {
    const int bin = thread + i * kThreads;
    if (bin >= bins) continue;
    const int count = total[bin], used = take[bin];
    const int first = before_source[i], local = local_count[i];
    local_take[bin] = count ? int(int64_t(first + local) * used / count -
                                  int64_t(first) * used / count) : 0;
  }
  if (thread == 0) local_take[bins] = accept;
  if (thread < geometry.endpoint_fields()) {
    int value = winner >= 0 ? winning_endpoints[thread] : 0;
    if (accept && thread >= send_offset)
      value = thread < receive_offset ? send[thread - send_offset] : recv_debt[thread - receive_offset];
    published[thread] = value;
  }
}

__device__ void publish(const int64_t* logical, const int64_t* original,
    const uint8_t* cover_mask, const int* live, const int* slots, const int* proposals,
    const int* offer_order, const int* edge_masks, const int* tile_prefixes, const int* quotas,
    int64_t* output, int* rank_slots, int tokens, int topk, PlannerGeometry geometry,
    unsigned slot_rank_multiplier, int* histogram) {
  const int experts = geometry.experts, bins = offer_bins(geometry), num_slots = 2 * experts;
  const int thread = threadIdx.x;
  for (int slot = thread; slot < num_slots; slot += kThreads) histogram[slot] = 0;
  __syncthreads();

  if (quotas[bins]) {
    const int lanes_per_token = topk == 1 ? 1 : 1 << (32 - __clz(topk - 1));
    const int edge = thread % lanes_per_token;
    const int group_start = (thread % 32) - edge;
    const unsigned group = (0xffffffffu >> (32 - lanes_per_token)) << group_start;
    const int tokens_per_block = kThreads / lanes_per_token;
    for (int token = blockIdx.x * tokens_per_block + thread / lanes_per_token;
         token < tokens; token += gridDim.x * tokens_per_block) {
      unsigned moves = 0;
      int dest = 0;
      if (edge == 0) {
        const int bin = proposals[token];
        if (bin < bins && offer_order[token] + tile_prefixes[(token / kThreads) * bins + bin] < quotas[bin]) {
          moves = edge_masks[token];
          dest = bin & (geometry.ranks - 1);
        }
      }
      moves = __shfl_sync(group, moves, 0, lanes_per_token);
      dest = __shfl_sync(group, dest, 0, lanes_per_token);
      if (edge < topk) {
        const int i = token * topk + edge;
        int slot = original[i];
        const unsigned cover = cover_mask[token];
        if (moves & (1u << edge)) {
          slot = slots[dest * experts + logical[i]];
        } else if (cover && !(cover & (1u << __umulhi(unsigned(slot), slot_rank_multiplier)))) {
          const int expert = logical[i];
          const int rank = __ffs(live[expert] & cover) - 1;
          slot = slots[rank * experts + expert];
        }
        output[i] = slot;
        count_published_slot(slot, num_slots, histogram);
      }
    }
  } else {
    for (int i = blockIdx.x * kThreads + thread; i < tokens * topk; i += gridDim.x * kThreads) {
      const int slot = original[i];
      output[i] = slot;
      count_published_slot(slot, num_slots, histogram);
    }
  }
  __syncthreads();
  for (int slot = thread; slot < num_slots; slot += kThreads)
    if (histogram[slot]) atomicAdd(rank_slots + slot, histogram[slot]);
}

struct Buffers {
  const int64_t *logical, *original_routes;
  const int *reverse, *candidate_endpoints, *selected;
  int *slots, *live;
  ulonglong2* covers;
  int *menu, *proposals, *offer_order, *edge_masks, *tile_offer_counts;
  int* offer_quotas;  // The final entry holds the acceptance decision.
  uint8_t* cover_mask;
  int64_t* physical;
  int *repaired_endpoints, *slot_counts;
};

// Outputs the repaired routes, endpoints, and per-slot counts.
__global__ void __launch_bounds__(kThreads) refine_routes(
    Buffers buffers, WindowView window, int tokens, int topk, int source, PlannerGeometry geometry,
    unsigned slot_rank_multiplier) {
  // The cooperative phases share scratch. The quota solver loads int4 packets.
  extern __shared__ int4 aligned_scratch[];
  int* shared = reinterpret_cast<int*>(aligned_scratch);
  auto grid = cooperative_groups::this_grid();
  const int tiles = (tokens + kThreads - 1) / kThreads;
  const int fields = proposal_fields(geometry), bins = offer_bins(geometry);
  const int num_slots = 2 * geometry.experts;
  int* proposal_row = window.local_row();
  int* slot_row = proposal_row + fields;
  for (int i = blockIdx.x * kThreads + threadIdx.x; i < fields + num_slots;
       i += gridDim.x * kThreads)
    proposal_row[i] = 0;
  for (int variant = blockIdx.x; variant < kCoverVariants; variant += gridDim.x) {
    build_tables(variant, buffers.reverse, buffers.candidate_endpoints, buffers.selected, buffers.slots,
        buffers.live, buffers.covers, buffers.menu, source, geometry, slot_rank_multiplier, shared);
    __syncthreads();
  }
  grid.sync();

  // Tile indices preserve the original token order within each offer bin.
  for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    propose(tile, buffers.logical, buffers.original_routes, buffers.selected, buffers.live, buffers.covers,
        buffers.menu, buffers.cover_mask, buffers.proposals, buffers.offer_order, buffers.edge_masks,
        buffers.tile_offer_counts, proposal_row, tokens, topk, source, geometry, slot_rank_multiplier, shared);
    __syncthreads();
  }
  grid.sync();

  if (blockIdx.x != 0 || gridDim.x == 1) {
    const int prefix_block = gridDim.x == 1 ? 0 : blockIdx.x - 1;
    const int prefix_blocks = max(1, int(gridDim.x) - 1);
    for (int bin = prefix_block * kWarps + threadIdx.x / 32; bin < bins; bin += prefix_blocks * kWarps)
      scan_offer_counts(bin, buffers.tile_offer_counts, tiles, bins);
  }
  if (blockIdx.x == 0)
    solve_repair_quotas(window, source, buffers.candidate_endpoints, buffers.selected,
        buffers.offer_quotas, buffers.repaired_endpoints, geometry, shared);
  grid.sync();

  publish(buffers.logical, buffers.original_routes, buffers.cover_mask, buffers.live, buffers.slots,
      buffers.proposals, buffers.offer_order, buffers.edge_masks, buffers.tile_offer_counts, buffers.offer_quotas,
      buffers.physical, slot_row, tokens, topk, geometry, slot_rank_multiplier, shared);
  grid.sync();
  if (blockIdx.x == 0) {
    // All ranks have finished reading proposals when they reach this rendezvous.
    const ncclCoopCta coop{};
    ncclLsaBarrierSession<ncclCoopCta> lsa(coop, window.comm, ncclTeamTagLsa(), 0);
    lsa.sync(coop, cuda::memory_order_acq_rel);
    for (int slot = threadIdx.x; slot < num_slots; slot += kThreads) {
      int total = 0;
      for (int rank = 0; rank < geometry.ranks; ++rank) total += window.row(rank)[fields + slot];
      buffers.slot_counts[slot] = total;
    }
    lsa.sync(coop, cuda::memory_order_acq_rel);
    if (threadIdx.x == 0) INFIEPFLOW_DEVICE_ASSERT(*buffers.selected >= 0);
  }
}
}  // namespace token_cover

class Repair {
 public:
  static constexpr int window_ints(PlannerGeometry geometry) {
    return token_cover::proposal_fields(geometry) + 2 * geometry.experts;
  }
  torch::Tensor physical, endpoints;

  Repair(torch::Tensor logical, torch::Tensor original, torch::Tensor reverse,
      torch::Tensor original_metrics, torch::Tensor selected, int source, PlannerGeometry geometry)
      : logical_(logical), original_(original), reverse_(reverse), original_metrics_(original_metrics),
        selected_(selected), geometry_(geometry), tokens_(logical.size(0)), topk_(logical.size(1)),
        source_(source), shared_bytes_(token_cover::shared_bytes(geometry)),
        slot_rank_multiplier_(UINT32_MAX / geometry.slots_per_rank() + 1) {
    // For a valid slot ID the rounded reciprocal adds less than 1 / slots_per_rank.
    static_assert(2ull * kMaxExperts * kMaxExperts < (1ull << 32));
    const auto ints = logical_.options().dtype(torch::kInt32);
    const int tiles = (tokens_ + kThreads - 1) / kThreads;
    const int bins = token_cover::offer_bins(geometry);
    int active_blocks = 0, sm_count = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active_blocks, token_cover::refine_routes, kThreads, shared_bytes_));
    CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, logical_.get_device()));
    INFIEPFLOW_HOST_ASSERT(active_blocks > 0, "Insufficient cooperative residency for planner repair");
    // Proposal tiles can use fewer CTAs than publishing the final edges.
    blocks_ = std::min(sm_count, (tokens_ * topk_ + kThreads - 1) / kThreads);

    slots_ = torch::empty({geometry.ranks, geometry.experts}, ints);
    live_ = torch::empty({geometry.experts}, ints);
    cover_bits_ = torch::empty({token_cover::kCoverVariants, geometry.experts, 2}, logical_.options());
    cover_menu_ = torch::empty({token_cover::kCoverVariants, token_cover::cover_count(geometry)}, ints);
    cover_mask_ = torch::empty({tokens_}, logical_.options().dtype(torch::kUInt8));
    proposals_ = torch::empty({tokens_}, ints);
    offer_order_ = torch::empty_like(proposals_);
    edge_masks_ = torch::empty_like(proposals_);
    tile_offer_counts_ = torch::empty({tiles, bins}, ints);
    offer_quotas_ = torch::empty({bins + 1}, ints);
    physical = torch::empty_like(original_);
    endpoints = torch::empty({geometry.endpoint_fields()}, ints);
  }

  void refine_routes(WindowView window, const torch::Tensor& slot_counts, cudaStream_t stream) {
    token_cover::Buffers buffers{
        logical_.data_ptr<int64_t>(), original_.data_ptr<int64_t>(), reverse_.data_ptr<int>(),
        original_metrics_.data_ptr<int>(), selected_.data_ptr<int>(), slots_.data_ptr<int>(),
        live_.data_ptr<int>(), reinterpret_cast<ulonglong2*>(cover_bits_.data_ptr<int64_t>()),
        cover_menu_.data_ptr<int>(), proposals_.data_ptr<int>(), offer_order_.data_ptr<int>(),
        edge_masks_.data_ptr<int>(), tile_offer_counts_.data_ptr<int>(), offer_quotas_.data_ptr<int>(),
        cover_mask_.data_ptr<uint8_t>(), physical.data_ptr<int64_t>(), endpoints.data_ptr<int>(),
        slot_counts.data_ptr<int>()};
    void* arguments[] = {&buffers, &window, &tokens_, &topk_, &source_, &geometry_, &slot_rank_multiplier_};
    CUDA_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(token_cover::refine_routes),
        blocks_, kThreads, arguments, shared_bytes_, stream));
  }

 private:
  torch::Tensor logical_, original_, reverse_, original_metrics_, selected_;
  torch::Tensor slots_, live_, cover_bits_, cover_menu_, cover_mask_;
  torch::Tensor proposals_, offer_order_, edge_masks_, tile_offer_counts_, offer_quotas_;
  PlannerGeometry geometry_;
  int tokens_, topk_, source_, blocks_;
  size_t shared_bytes_;
  unsigned slot_rank_multiplier_;
};
}  // namespace infiepflow::planner::repair
