"""Frame-owned snapshots of final slot counts for early DeepEP dispatch."""
from dataclasses import dataclass

import torch


def local_slot_counts(counts, *, rank, ranks):
    if (ranks <= 0 or not 0 <= rank < ranks or counts.numel() % ranks
            or counts.dtype != torch.int32 or not counts.is_contiguous()):
        raise ValueError('Expected contiguous int32 physical counts partitioned by EP rank')
    return counts.reshape(ranks, -1)[rank]


@dataclass(frozen=True)
class DispatchCountSnapshot:
    host: torch.Tensor
    ready: object
    device_counts: torch.Tensor


class EarlyDispatchCounts:
    def __init__(self, device, *, rank, ranks):
        self.device, self.rank, self.ranks = device, rank, ranks
        self.stream = torch.cuda.Stream(device=device)

    def allocate_storage(self, slots):
        """Cold device/pinned payload pair; EventHandle readiness stays invocation-owned."""
        if type(slots) is not int or slots <= 0 or slots % self.ranks:
            raise ValueError('Counts storage must partition evenly across EP ranks')
        size = slots // self.ranks
        return DispatchCountSnapshot(
            torch.empty(size, dtype=torch.int32, pin_memory=True), None,
            torch.empty(size, dtype=torch.int32, device=self.device))

    def capture(self, counts, *, out=None):
        from deep_ep.utils import EventHandle
        if counts.device != self.device:
            raise ValueError('Counts must be on this runtime CUDA device')
        # Own the source too: a later planner invocation may reuse its scratch.
        source = local_slot_counts(counts, rank=self.rank, ranks=self.ranks)
        if out is None:
            local = source.clone()
            host = torch.empty(local.shape, dtype=torch.int32, pin_memory=True)
        else:
            local, host = out.device_counts, out.host
            if (local.shape != source.shape or local.device != source.device
                    or local.dtype != torch.int32 or not local.is_contiguous()
                    or host.shape != source.shape or host.device.type != 'cpu'
                    or host.dtype != torch.int32 or not host.is_contiguous() or not host.is_pinned()):
                raise ValueError('Incompatible early counts output storage')
            local.copy_(source)
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            host.copy_(local, non_blocking=True)
            ready = EventHandle()
        local.record_stream(self.stream)
        return DispatchCountSnapshot(host, ready, local)
