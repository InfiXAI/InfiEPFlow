"""Shared timing and traffic accounting for the EP operator benchmarks."""
import os
from contextlib import contextmanager

import torch
import torch.distributed as dist

QWEN3_EXPERTS = 128
QWEN3_TOPK = 8
QWEN3_WEIGHT_SHAPES = ((1536, 2048), (2048, 768))


@contextmanager
def ep_group():
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    dist.init_process_group('nccl', device_id=device)
    try:
        yield dist.group.WORLD, device
    finally:
        dist.destroy_process_group()


def measure_latency(operation, group, device):
    """CUDA event time per invocation, summarized over the slowest rank of each sample."""
    for _ in range(5):
        operation()
    torch.cuda.synchronize(device)
    dist.barrier(group=group, device_ids=[device.index])
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(30)]
    for begin, end in events:
        begin.record()
        operation()
        end.record()
    events[-1][1].synchronize()
    samples = torch.tensor([begin.elapsed_time(end) * 1000 for begin, end in events], device=device)
    dist.all_reduce(samples, op=dist.ReduceOp.MAX, group=group)
    p50, p95 = torch.quantile(samples, torch.tensor([0.5, 0.95], device=device)).tolist()
    return dict(p50_us=p50, p95_us=p95)


def replica_traffic(reverse, ranks, bytes_per_replica, *, slot_counts=None):
    """Count master-to-replica copies with slot counts, or replica-to-master reductions."""
    slots = reverse.numel() // (2 * ranks)
    replicas = reverse.view(ranks, 2 * slots)[:, slots:].tolist()
    counts = slot_counts.view(ranks, 2 * slots)[:, slots:].tolist() if slot_counts is not None else None
    sent, received, per_rank = [0] * ranks, [0] * ranks, [0] * ranks
    for rank, row in enumerate(replicas):
        for slot, expert in enumerate(row):
            if expert < 0 or (counts is not None and counts[rank][slot] == 0):
                continue
            per_rank[rank] += 1
            owner = expert // slots
            source, destination = (owner, rank) if counts is not None else (rank, owner)
            if source != destination:
                sent[source] += bytes_per_replica
                received[destination] += bytes_per_replica
    return dict(bytes_per_replica=bytes_per_replica, replica_slots_per_rank=per_rank,
                remote_send_bytes=sent, remote_recv_bytes=received, remote_bytes=sum(sent))


def with_bandwidth(latency, traffic):
    # Bytes / microseconds / 1000 gives decimal GB/s. Count each peer transfer once.
    divisor = 1000 * latency['p50_us']
    peak_bytes = max(max(traffic['remote_send_bytes']), max(traffic['remote_recv_bytes']))
    return dict(**latency, aggregate_gb_s=traffic['remote_bytes'] / divisor, peak_endpoint_gb_s=peak_bytes / divisor)
