"""Cold per-layer metadata slots, retired by the existing replica-reduce fence.

Only storage is reused. Each invocation still receives a distinct Frame/lease;
unexpected concurrent invocations keep the owned-allocation correctness path.
"""
from dataclasses import dataclass
import os

from ..planner import SavedPlan


def frame_storage_enabled(config, environ=None):
    environ = os.environ if environ is None else environ
    value = environ.get('INFIEPFLOW_FRAME_STORAGE_POOL', '1')
    if value not in ('0', '1'):
        raise ValueError('INFIEPFLOW_FRAME_STORAGE_POOL must be 0 or 1')
    return (value == '1' and getattr(config, 'pipeline_model_parallel_size', 1) == 1
            and getattr(config, 'virtual_pipeline_model_parallel_size', None) in (None, 1))


def layer_storage_slots(layer):
    """Expose ordinary and native two-live-frame storage to lifetime audits."""
    slots = getattr(layer, 'storage_slots', None)
    if slots is not None:
        return slots
    slot = getattr(layer, 'storage', None)
    return () if slot is None else (slot,)


@dataclass(frozen=True)
class StorageLease:
    slot: object
    generation: int

    def validate(self):
        if not self.slot.active or self.slot.generation != self.generation:
            raise RuntimeError('Frame storage lease is stale or retired')


class FrameStorage:
    def __init__(self, plan, *, schedule=None, counts=None):
        self.plan, self.schedule, self.counts = plan, schedule, counts
        self.generation = 0
        self.active = False
        self.completion = None
        self.acquisitions = self.reuses = self.fallbacks = self.retirements = 0

    @classmethod
    def allocate(cls, owner):
        plan = SavedPlan.allocate(owner.config, owner.device)
        schedule = owner.overlap.allocate_schedule_storage() if owner.overlap is not None else None
        counts = owner.early_dispatch.allocate_storage(2 * owner.config.experts) if owner.early_dispatch is not None else None
        return cls(plan, schedule=schedule, counts=counts)

    def acquire(self, stream):
        if self.active:
            self.fallbacks += 1
            return None
        if self.completion is not None:
            # The event is a distinct invocation-owned object. Import its
            # dependency before any plan/count write, without querying the host.
            stream.wait_event(self.completion)
            self.reuses += 1
        self.active = True
        self.generation += 1
        self.acquisitions += 1
        return StorageLease(self, self.generation)

    def retire(self, lease, completion):
        if lease.slot is not self:
            raise RuntimeError('Frame storage lease belongs to a different slot')
        lease.validate()
        if completion is None:
            raise ValueError('Frame storage retirement requires a GPU completion fence')
        self.completion = completion
        self.active = False
        self.retirements += 1

    def stats(self):
        tensors = [getattr(self.plan, name, None) for name in
                   ('logical', 'physical', 'reverse', 'selected', 'endpoints', 'slot_counts')]
        if self.schedule is not None:
            tensors += [self.schedule.tasks, self.schedule.control, self.schedule.owner_locations]
        if self.counts is not None:
            tensors.append(self.counts.device_counts)
        return dict(generation=self.generation, active=self.active,
                    acquisitions=self.acquisitions, reuses=self.reuses,
                    fallbacks=self.fallbacks, retirements=self.retirements,
                    device_bytes=sum(t.numel() * t.element_size() for t in tensors if t is not None),
                    pinned_cpu_bytes=0 if self.counts is None else self.counts.host.numel() * self.counts.host.element_size())
