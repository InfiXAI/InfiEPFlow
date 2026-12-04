"""CUDA planner with invocation-owned metadata and prebuilt CUDA extensions.

Only current logical top-k enters the solver. Construct the communicator and
capture the CUDA graph once when initializing a planner.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, isfinite

import torch
import torch.distributed as dist

from .. import native


@dataclass(frozen=True)
class PlannerConfig:
    ranks: int
    experts: int
    topk: int
    # Number of source tokens per EP rank.
    tokens: int
    # Maximum destination rank load as a multiple of the EP group mean. 1.03 means 3% more than the mean.
    max_load_cap: float = 1.03

    # Reserved for inter-node scoring. Single-node scores are independent of this setting.
    inter_node_cost: float = 3.0

    def __post_init__(self):
        if self.ranks not in native.SUPPORTED_EP_SIZES:
            raise ValueError(f"infiepflow supports single-node EP sizes {native.SUPPORTED_EP_SIZES}, got {self.ranks}")
        if self.experts not in native.SUPPORTED_EXPERT_COUNTS:
            raise ValueError(f"infiepflow supports expert counts {native.SUPPORTED_EXPERT_COUNTS}, got {self.experts}")
        # Native kernels support at most 32 selected experts per token.
        if self.tokens <= 0 or not 1 <= self.topk <= min(32, self.experts):
            raise ValueError("infiepflow needs a positive token count and a valid top-k up to 32")
        if (isinstance(self.max_load_cap, bool) or not isfinite(self.max_load_cap)
                or self.max_load_cap < 1.0):
            raise ValueError("infiepflow max_load_cap must be a finite ratio of at least 1.0")
        if (isinstance(self.inter_node_cost, bool) or not isfinite(self.inter_node_cost)
                or not 0 < self._inter_node_weight <= torch.iinfo(torch.int32).max):
            raise ValueError("infiepflow inter_node_cost must round to a positive int32 weight when scaled by 1000")

    @property
    def _inter_node_weight(self):
        return round(Fraction(str(self.inter_node_cost)) * 1000)

    @property
    def replica_slots(self):
        return self.experts // self.ranks

    @property
    def max_rank_load(self):
        """Integer token-expert assignments allowed on a destination rank."""
        ratio = min(Fraction(str(self.max_load_cap)), self.ranks)
        # Round the per-rank load limit up to a whole number of assignments.
        return ceil(self.tokens * self.topk * ratio)


@dataclass(frozen=True)
class SavedPlan:
    logical: torch.Tensor
    physical: torch.Tensor
    reverse: torch.Tensor
    selected: torch.Tensor
    endpoints: torch.Tensor
    slot_counts: torch.Tensor

    @classmethod
    def capture(cls, logical, workspace, *, out=None):
        """Snapshot routing into fresh or preallocated output buffers.

        Supplied ``out`` buffers must match ``allocate`` for this planner's config and device.
        """
        sources = (logical, workspace.physical, workspace.reverse, workspace.selected,
                   workspace.endpoints, workspace.slot_counts)
        if out is None:
            return cls(*(source.detach().clone() for source in sources))
        targets = (out.logical, out.physical, out.reverse, out.selected, out.endpoints, out.slot_counts)
        for target, source in zip(targets, sources):
            target.copy_(source)
        return cls(*targets)

    @classmethod
    def allocate(cls, config, device):
        """Allocate output buffers. Reuse them after prior consumers complete."""
        ids = lambda: torch.empty((config.tokens, config.topk), dtype=torch.int64, device=device)
        ints = lambda size: torch.empty(size, dtype=torch.int32, device=device)
        return cls(ids(), ids(), ints(2 * config.experts), ints(1), ints(5 * config.ranks),
                   ints(2 * config.experts))

    def map_routes(self, logical, probabilities):
        if logical.shape != self.logical.shape or probabilities.shape != logical.shape:
            raise ValueError("infiepflow replay source shape changed")
        torch._assert_async((logical == self.logical).all(), "infiepflow recompute routing changed")
        return self.physical, probabilities


class Planner:
    """
    Bind a ``PlannerConfig`` to an EP NCCL process group and a local CUDA device.
    Each ``SavedPlan`` includes final EP-wide route counts per physical expert slot.
    Construct with matching settings on all ranks in ``group`` and close before
    destroying the group.
    """

    def __init__(self, config, group, device):
        self.config, self.group = config, group
        self.device = torch.device(device)
        self.closed = False
        extension = native.load_extension('planner')
        with torch.cuda.device(self.device):
            # avoid lazy initialization
            probe = torch.zeros(1, dtype=torch.int32, device=self.device)
            dist.all_reduce(probe, group=group)
            torch.cuda.synchronize(self.device)

            comm = group._get_backend(self.device)._comm_ptr()
            self.input = (torch.arange(config.tokens * config.topk, device=self.device)
                          .reshape(config.tokens, config.topk) % config.experts)
            self.workspace = extension.Planner(self.input, comm, group.rank(), config.max_rank_load,
                                               config._inter_node_weight, config.ranks, config.experts)

            # Warm up and capture on a dedicated stream, with explicit ordering
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                self.workspace.run()

            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.workspace.run()
            self.done = torch.cuda.Event()
            self.done.record(stream)

    @torch.no_grad()
    def __call__(self, logical, *, out=None):
        """Plan for CUDA int64 expert IDs of shape ``[tokens, topk]`` on this device."""
        if self.closed:
            raise RuntimeError("infiepflow planner is closed")

        with torch.cuda.device(self.device), torch.autograd.profiler.record_function("infiepflow/planner"):
            # make sure the last planner finished
            stream = torch.cuda.current_stream(self.device)
            stream.wait_event(self.done)
            self.input.copy_(logical)
            self.graph.replay()
            saved = SavedPlan.capture(logical, self.workspace, out=out)
            self.done.record(stream)
            return saved

    def close(self):
        if not self.closed:
            self.done.synchronize()
            self.graph.reset()
            self.workspace.close()
            self.closed = True
