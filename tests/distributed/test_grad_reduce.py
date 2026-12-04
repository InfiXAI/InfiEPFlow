"""Check replica gradient reduction with torchrun --standalone --nproc-per-node=8.

Pass --benchmark to sweep the number of Qwen3 replica gradients per rank.
"""
import argparse
import json
from types import SimpleNamespace

import torch

from benchmark_utils import (
    QWEN3_EXPERTS, QWEN3_WEIGHT_SHAPES, ep_group, measure_latency, replica_traffic, with_bandwidth,
)
from infiepflow.communication.transport import NCCLTransport
from infiepflow.storage.arena import ReplicaArena


def replica_grad(pattern, rank, slot, slots, version):
    sign = -1 if rank % 2 else 1
    return pattern + sign * (rank * slots + slot + 1) / 1024 + version


def bind_master_grads(transport, arena, device):
    grads = [torch.empty((arena.slots, size), dtype=torch.float32, device=device) for size in arena.sizes]
    pointers = [grad.data_ptr() for pair in zip(*grads) for grad in pair]
    return grads, transport.bind_master_grads(pointers)


def check_reduce(group, device):
    rank, ranks = group.rank(), group.size()
    slots, fc1, fc2 = 4, 65544, 32772
    arena = ReplicaArena(slots, (fc1,), (fc2,), torch.bfloat16, device, allocate_gradients=False)
    pattern = (torch.arange(fc1 + fc2, device=device) % 19 - 9) / 32

    masters = [list(range(peer * slots, (peer + 1) * slots)) for peer in range(ranks)]
    # Include same-rank contributions, a hot master on rank 0, and an unused slot.
    mixed = [[0, ((peer + 1) % ranks) * slots + 1, -1, peer * slots + 2] for peer in range(ranks)]
    inactive = [[-1] * slots for _ in range(ranks)]
    transport = NCCLTransport(group, arena)
    try:
        master_grads, binding = bind_master_grads(transport, arena, device)
        for version, replicas in enumerate((mixed, inactive, mixed)):
            reverse = torch.tensor([a + b for a, b in zip(masters, replicas)], dtype=torch.int32, device=device)
            plan = SimpleNamespace(reverse=reverse.flatten())
            source = torch.stack([replica_grad(pattern, rank, slot, slots, version) for slot in range(slots)])
            if rank == ranks - 1:
                torch.cuda._sleep(3_000_000)
            arena.grads.copy_(source)
            for grad in master_grads:
                grad.fill_(0.125)

            transport.reduce(plan, binding)
            transport.wait()
            source_after_reduce = arena.grads.clone()
            # Reuse the shared gradient bank without synchronizing the host.
            arena.grads.fill_(float('nan'))

            expected = torch.full((slots, fc1 + fc2), 0.125, dtype=torch.float32, device=device)
            for peer, row in enumerate(replicas):
                for slot, expert in enumerate(row):
                    if rank * slots <= expert < (rank + 1) * slots:
                        expected[expert % slots].add_(replica_grad(pattern, peer, slot, slots, version))
            for actual, reference in zip(master_grads, expected.split(arena.sizes, dim=1)):
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            torch.testing.assert_close(source_after_reduce, source, rtol=0, atol=0)
    finally:
        transport.close()


def benchmark_reduce(group, device, replica_counts):
    rank, ranks = group.rank(), group.size()
    slots = QWEN3_EXPERTS // ranks
    if any(not 1 <= count <= slots for count in replica_counts):
        raise ValueError(f'Replicas per rank must be between 1 and {slots}')

    masters = torch.arange(QWEN3_EXPERTS, dtype=torch.int32, device=device).view(ranks, slots)
    # Each rank reduces to the next rank, keeping send and receive volumes balanced.
    remote_masters = masters.roll(-1, dims=0)
    replica_slots = torch.arange(slots, device=device)
    arena = ReplicaArena(slots, *QWEN3_WEIGHT_SHAPES, torch.bfloat16, device, allocate_gradients=False)
    transport = NCCLTransport(group, arena)
    try:
        master_grads, binding = bind_master_grads(transport, arena, device)
        bytes_per_replica = arena.grads.shape[1] * arena.grads.element_size()
        arena.grads.fill_(0.25)
        for count in replica_counts:
            replicas = torch.where(replica_slots < count, remote_masters, -1)
            plan = SimpleNamespace(reverse=torch.cat((masters, replicas), dim=1).flatten())
            for grad in master_grads:
                grad.zero_()

            def reduce():
                transport.reduce(plan, binding)
                transport.wait()

            latency = measure_latency(reduce, group, device)
            if rank == 0:
                traffic = replica_traffic(plan.reverse, ranks, bytes_per_replica)
                print(json.dumps(dict(operator='grad_reduce', ep=ranks, experts=QWEN3_EXPERTS,
                                      replicas_per_rank=count, placement='ring',
                                      weight_shapes=QWEN3_WEIGHT_SHAPES, dtype='float32', **traffic,
                                      reduce=with_bandwidth(latency, traffic))), flush=True)
    finally:
        transport.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--replicas-per-rank', type=int, nargs='+', default=(1, 2, 4, 8, 16),
                        help='Active remote replica counts to benchmark on each rank')
    args = parser.parse_args()
    with ep_group() as (group, device):
        if args.benchmark:
            benchmark_reduce(group, device, args.replicas_per_rank)
        else:
            check_reduce(group, device)
            if group.rank() == 0:
                print(f'Gradient reduction passed EP{group.size()}')


if __name__ == '__main__':
    main()
