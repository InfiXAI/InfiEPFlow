"""Asynchronous intra-node replica gradient reduction."""
import torch

from ..native import SUPPORTED_EP_SIZES, load_extension


def build_transfers(layout):
    """Stable (logical expert, owner rank, replica rank, replica slot) ordering."""
    ranks = len(layout)
    if ranks not in SUPPORTED_EP_SIZES or not layout[0] or len(layout[0]) % 2:
        raise ValueError("Invalid infiepflow placement geometry")
    masters = len(layout[0]) // 2
    edges = []
    for rank, row in enumerate(layout):
        if (len(row) != 2 * masters
                or row[:masters] != list(range(rank * masters, (rank + 1) * masters))):
            raise ValueError("infiepflow requires identity masters")
        active = [e for e in row[masters:] if e != -1]
        if len(active) != len(set(active)) or any(not 0 <= e < ranks * masters for e in active):
            raise ValueError("Invalid or duplicate replica slot")
        edges.extend((e, e // masters, rank, slot)
                     for slot, e in enumerate(row[masters:]) if e >= 0)
    return sorted(edges)


class NCCLTransport:
    def __init__(self, ep_group, arena):
        self.arena = arena
        self.ep_size = ep_group.size()
        self.device = arena.weights.device
        grad_extension = load_extension('grad_reduce')
        # Planner initialization has already initialized this EP communicator.
        comm = ep_group._get_backend(self.device)._comm_ptr()
        self.stream = torch.cuda.Stream(device=self.device)
        self.pending_reduction = None
        self.grad_reduce = grad_extension.GradReducer(comm, arena.weights, arena.sizes[0])
        # Install registered storage before creating the replica operands.
        arena.grads = self.grad_reduce.replica_grads()

    def bind_master_grads(self, pointers):
        return self.grad_reduce.bind_master_grads(
            torch.tensor(pointers, dtype=torch.int64, device=self.device))

    def reduce(self, plan, grad_binding):
        if self.pending_reduction is not None:
            raise RuntimeError("infiepflow gradient source reused before completion")
        stream = self.stream
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream), torch.autograd.profiler.record_function("infiepflow/wgrad_reduce"):
            # Autograd may release a saved frame before this side stream finishes.
            reverse = plan.reverse
            reverse.record_stream(stream)
            self.grad_reduce.run(reverse, grad_binding)
            completion = torch.cuda.Event()
            completion.record(stream)
        self.pending_reduction = completion
        return completion

    def wait(self):
        if self.pending_reduction is not None:
            torch.cuda.current_stream(self.device).wait_event(self.pending_reduction)
            self.pending_reduction = None

    def close(self):
        self.stream.synchronize()
        torch.cuda.synchronize(self.device)
        self.grad_reduce.close()
