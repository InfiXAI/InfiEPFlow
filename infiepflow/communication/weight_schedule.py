"""Build an invocation-owned replica copy schedule on the current CUDA stream."""
from dataclasses import dataclass

import torch

from ..native import MAX_WEIGHT_JOBS, load_extension


@dataclass(frozen=True)
class WeightSchedule:
    tasks: torch.Tensor  # [capacity, 7], valid rows given by control[0]
    control: torch.Tensor  # [active copies, rounds, status]
    owner_locations: torch.Tensor  # [logical expert, (master rank, master slot)]
    ready: torch.cuda.Event


class WeightScheduler:
    def __init__(self, ranks, experts, replica_slots, *, device):
        if (not 1 <= ranks <= 32 or not 1 <= experts <= 16384 or experts % ranks
                or not 0 <= replica_slots <= min(256, experts // ranks)):
            raise ValueError('Invalid weight schedule geometry')
        self.ranks, self.experts, self.replica_slots = ranks, experts, replica_slots
        self.capacity = ranks * replica_slots
        if self.capacity > MAX_WEIGHT_JOBS:
            raise ValueError('Weight schedule exceeds the replica job limit')
        self.device = torch.device(device)
        if self.device.type != 'cuda':
            raise ValueError('Weight schedule requires CUDA')
        self.native = load_extension('weight_schedule')

    def allocate(self):
        options = dict(device=self.device, dtype=torch.int32)
        return WeightSchedule(torch.empty((self.capacity, self.native.task_columns), **options),
                              torch.empty(3, **options),
                              torch.empty((self.experts, 2), **options),
                              torch.cuda.Event())

    def prepare(self, reverse, slot_counts, *, out=None):
        schedule = self.allocate() if out is None else out
        self.native.schedule(reverse, slot_counts, schedule.tasks, schedule.control,
                             schedule.owner_locations, self.ranks, self.experts, self.replica_slots)
        schedule.ready.record(torch.cuda.current_stream(self.device))
        return schedule
