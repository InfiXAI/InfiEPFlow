"""Check the CUDA scheduler on one GPU without a process group.

The EP copy/GEMM overlap timings are in distributed/test_weight_copy.py --benchmark.
"""
from collections import Counter

import torch

from infiepflow.communication.weight_schedule import WeightScheduler


def check_credit_chains(tasks, rank_column, previous_column, credits):
    heads = Counter()
    predecessors = set()
    for index, task in enumerate(tasks):
        rank = task[rank_column]
        previous = task[previous_column]
        if previous == -1:
            heads[rank] += 1
        else:
            assert 0 <= previous < index
            assert tasks[previous][rank_column] == rank
            assert previous not in predecessors
            assert tasks[previous][6] & (1 << task[1]), 'Dependent destination was not notified'
            predecessors.add(previous)
    assert max(heads.values(), default=0) <= credits


def check_schedule(device, slots):
    ranks, experts = 8, 8 * slots
    # Use a non-identity master layout so the owner lookup must use reverse.
    masters = [list(reversed(range(rank * slots, (rank + 1) * slots))) for rank in range(ranks)]
    replicas = [masters[1][:]] + [masters[0][:] for _ in range(ranks - 1)]
    replicas[1][slots // 2:] = masters[2][slots // 2:]
    owner_locations = [[expert // slots, slots - 1 - expert % slots] for expert in range(experts)]

    rows, expected = [], []
    for destination, row in enumerate(replicas):
        row[-1] = -1
        rows.append(masters[destination] + row)
        # The last two slots have no tokens, including one allocated replica.
        for slot, expert in enumerate(row[:-2]):
            expected.append((expert // slots, destination, expert, slot))
    reverse = torch.tensor(rows, dtype=torch.int32, device=device).flatten()
    counts = torch.zeros_like(reverse).view(ranks, 2 * slots)
    counts[:, slots:-2] = torch.arange(1, slots - 1, device=device)
    counts = counts.flatten()

    scheduler = WeightScheduler(ranks, experts, slots, device=device)
    schedule = scheduler.prepare(reverse, counts)
    active, rounds, status = schedule.control.tolist()
    assert active == len(expected) and rounds > 1 and status == 0
    assert schedule.owner_locations.tolist() == owner_locations
    tasks = schedule.tasks[:active].tolist()
    assert sorted(tuple(task[:4]) for task in tasks) == sorted(expected)
    for source, destination, _, _, _, _, notify in tasks:
        mask = (1 << source) | (1 << destination)
        assert notify & mask == mask
    credits = scheduler.native.credits_per_rank
    check_credit_chains(tasks, rank_column=0, previous_column=4, credits=credits)
    check_credit_chains(tasks, rank_column=1, previous_column=5, credits=credits)

    scheduler.prepare(reverse, torch.zeros_like(counts), out=schedule)
    assert schedule.control.tolist() == [0, 0, 0]


if __name__ == '__main__':
    device = torch.device('cuda', torch.cuda.current_device())
    for slots in (16, 36):
        check_schedule(device, slots)
    print('Weight copy scheduler passed E128 and E288')
