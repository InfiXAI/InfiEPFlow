"""Check FC1/FC2 weight copies with torchrun --standalone --nproc-per-node=8.

Pass --benchmark to sweep Qwen3 shapes and compare serial and overlapped execution.
"""
import argparse
import json
from contextlib import ExitStack
from math import prod

import torch

from benchmark_utils import (
    QWEN3_EXPERTS, QWEN3_TOPK, QWEN3_WEIGHT_SHAPES, ep_group, measure_latency, replica_traffic, with_bandwidth,
)
from infiepflow.communication.weight_sync import ExpertWeightAddressBook, WeightSync
from infiepflow.gemm.cached_gemm import CachedGroupedGemm
from infiepflow.storage.registered_storage import allocate_parameter_buffer


TOKEN_COUNTS = (2048, 4096, 8192, 16384, 32768)


def allocate_experts(layers, slots, sizes, device):
    fc1, fc2 = sizes
    # Align each expert base to 16 bytes while keeping a partial FC2 tail.
    stride = (fc1 + fc2 + 7) // 8 * 8
    storage = allocate_parameter_buffer(layers * slots * stride, dtype=torch.bfloat16, device=device)
    return [[(row[:fc1], row[fc1:fc1 + fc2]) for row in bank]
            for bank in storage.view(layers, slots, stride)]


def payload(columns, expert, layer, version, component):
    return ((columns * 73 + expert * 151 + layer * 389 + version * 997 + component * 2371)
            % 16384 + 8192).short()


def copy_weights(sync, layer, schedule, *, backward=False):
    sync.begin(layer, schedule, backward=backward)
    if not backward:
        sync.start_fc2()
    ready = [sync.ready_signal(component) for component in range(2)]
    sync.finish()
    for flags, generation in ready:
        assert (flags == generation).all(), 'Replica ready flag was not published'


def check_copies(group, device):
    rank, ranks = group.rank(), group.size()
    slots, sizes = 8, (65544, 32772)
    weights = allocate_experts(2, slots, sizes, device)
    replicas, = allocate_experts(1, slots, sizes, device)
    columns = [torch.arange(size, dtype=torch.int32, device=device) for size in sizes]
    replica_rows = []
    for destination in range(ranks):
        owner = 0 if destination else 1
        replica_rows.append([owner * slots + slot for slot in range(slots - 1)] + [-1])
    rows = [list(range(peer * slots, (peer + 1) * slots)) + replica_rows[peer] for peer in range(ranks)]
    reverse = torch.tensor(rows, dtype=torch.int32, device=device).flatten()
    counts = torch.ones((ranks, 2 * slots), dtype=torch.int32, device=device)
    counts[:, -2:] = 0  # One inactive allocation and one unoccupied slot per rank.

    def check_weights(layer, version):
        for slot, (expert, parts) in enumerate(zip(replica_rows[rank], replicas)):
            for component, weight in enumerate(parts):
                if slot >= slots - 2:
                    assert (weight == -7).all(), 'An inactive slot was overwritten'
                else:
                    expected = payload(columns[component], expert, layer, version, component)
                    assert torch.equal(weight.view(torch.int16), expected), (layer, version, slot, component)

    sync = WeightSync(ExpertWeightAddressBook(weights, replicas), group=group)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    try:
        with torch.cuda.stream(stream):
            schedule = sync.scheduler.prepare(reverse, counts.flatten())
            for parts in replicas:
                for tensor in parts:
                    tensor.fill_(-7)
            last_version = 2
            for version in range(1, last_version + 1):
                sync.before_master_write()
                for layer, experts in enumerate(weights):
                    for slot, parts in enumerate(experts):
                        for component, weight in enumerate(parts):
                            weight.view(torch.int16).copy_(
                                payload(columns[component], rank * slots + slot, layer, version, component))

                # Both layers use the same replica buffer. Backward reloads layer 0 after layer 1.
                for layer, backward in ((0, False), (1, False), (0, True)):
                    copy_weights(sync, layer, schedule, backward=backward)
                    check_weights(layer, version)

            empty = sync.scheduler.prepare(reverse, torch.zeros_like(reverse))
            copy_weights(sync, 1, empty)
            check_weights(0, last_version)
    finally:
        stream.synchronize()
        sync.close()


def benchmark_placement(ranks, slots, device):
    masters = torch.arange(ranks * slots, dtype=torch.int32, device=device).view(ranks, slots)
    replica_rows = []
    for rank in range(ranks):
        owners = [(rank + 1 + slot % (ranks - 1)) % ranks for slot in range(slots)]
        if rank:
            # Two extra replicas per peer match the 30 sends in the Qwen3 EP8 reference.
            other_slots = [slot for slot, owner in enumerate(owners) if owner != 0]
            for slot in other_slots[:2]:
                owners[slot] = 0
        replica_rows.append([owner * slots + (slot + rank) % slots for slot, owner in enumerate(owners)])
    replicas = torch.tensor(replica_rows, dtype=torch.int32, device=device)
    return torch.cat((masters, replicas), dim=1).flatten()


def benchmark_copies(group, device, token_counts):
    from megatron.core.fusions.fused_bias_swiglu import weighted_bias_swiglu_impl

    rank, ranks = group.rank(), group.size()
    slots = QWEN3_EXPERTS // ranks
    sizes = tuple(prod(shape) for shape in QWEN3_WEIGHT_SHAPES)
    masters, = allocate_experts(1, slots, sizes, device)
    replicas, = allocate_experts(1, slots, sizes, device)
    torch.manual_seed(917 + rank)
    for parts in masters:
        for weight in parts:
            weight.normal_(std=0.02)
    bytes_per_replica = sum(sizes) * masters[0][0].element_size()

    # Hold the weight traffic fixed across the GEMM token sweep.
    reverse = benchmark_placement(ranks, slots, device)
    slot_counts = torch.ones_like(reverse)
    groups = 2 * slots
    max_expert_tokens = (max(token_counts) * QWEN3_TOPK + groups - 1) // groups
    with ExitStack() as resources:
        cache = CachedGroupedGemm(max_expert_tokens)
        resources.callback(cache.close)
        linears = []
        for component, shape in enumerate(QWEN3_WEIGHT_SHAPES):
            cache.prepare_linear(*shape)
            weights = [parts[component].view(shape) for parts in masters + replicas]
            grads = list(torch.empty((groups, *shape), dtype=torch.float32, device=device).unbind())
            linears.append(cache.bind_linear(weights, grads, slots))
        cache.prepare_overlap(slots)
        fc1, fc2 = linears
        sync = WeightSync(ExpertWeightAddressBook([masters], replicas), group=group)
        resources.callback(sync.close)

        schedule = sync.scheduler.prepare(reverse, slot_counts)
        if rank == 0:
            traffic = replica_traffic(reverse, ranks, bytes_per_replica, slot_counts=slot_counts)
        for tokens in token_counts:
            rows = tokens * QWEN3_TOPK
            per_slot, remainder = divmod(rows, groups)
            counts = torch.full((groups,), per_slot, dtype=torch.int32)
            counts[:remainder] += 1
            splits = cache.prepare_splits(counts, groups)
            hidden = torch.randn(rows, QWEN3_WEIGHT_SHAPES[0][1], dtype=torch.bfloat16, device=device) * 0.02
            probabilities = torch.full((rows, 1), 1 / QWEN3_TOPK, dtype=torch.float32, device=device)

            def copy():
                sync.begin(0, schedule)
                # Finish submits FC2 and joins both copies on the caller stream.
                sync.finish()

            def gemm():
                activated = weighted_bias_swiglu_impl(fc1.forward_prepared(hidden, splits), None, probabilities)
                return fc2.forward_prepared(activated, splits)

            def serial():
                copy()
                return gemm()

            def overlap():
                sync.begin(0, schedule)
                try:
                    first = fc1.forward_flags(hidden, splits, *sync.ready_signal(0))
                    sync.start_fc2()
                    activated = weighted_bias_swiglu_impl(first, None, probabilities)
                    return fc2.forward_flags(activated, splits, *sync.ready_signal(1))
                finally:
                    sync.finish()

            expected = serial()
            torch.testing.assert_close(overlap(), expected, rtol=0, atol=0)
            copy_time = measure_latency(copy, group, device)
            gemm_time = measure_latency(gemm, group, device)
            serial_time = measure_latency(serial, group, device)
            overlap_time = measure_latency(overlap, group, device)
            if rank == 0:
                savings = 100 * (1 - overlap_time['p50_us'] / serial_time['p50_us'])
                print(json.dumps(dict(operator='weight_copy', direction='forward', ep=ranks, experts=QWEN3_EXPERTS,
                                      topk=QWEN3_TOPK, tokens_per_rank=tokens, placement='fixed',
                                      weight_shapes=QWEN3_WEIGHT_SHAPES, dtype='bfloat16', **traffic,
                                      copy=with_bandwidth(copy_time, traffic), gemm=gemm_time,
                                      serial=serial_time, overlap=overlap_time, overlap_savings_percent=savings)),
                      flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--tokens', type=int, nargs='+', default=TOKEN_COUNTS, help='Per-rank token sweep')
    args = parser.parse_args()
    with ep_group() as (group, device):
        if args.benchmark:
            benchmark_copies(group, device, args.tokens)
        else:
            check_copies(group, device)
            if group.rank() == 0:
                print(f'Weight copy passed EP{group.size()} forward and backward')


if __name__ == '__main__':
    main()
