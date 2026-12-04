"""Register master and replica weights once and submit FC1/FC2 copies."""
import hashlib

import torch
import torch.distributed as dist

from ..native import load_extension
from .weight_schedule import WeightScheduler


class ExpertWeightAddressBook:
    """Storage windows plus [window, byte offset, byte count] expert ranges.

    ``masters`` is [local layer][master expert][component Tensor]. ``replicas``
    is [shared replica slot][component Tensor]. Component shapes are opaque;
    corresponding component byte counts/dtypes must match within this book.
    Windows retain allocation ownership even when other views go out of scope.
    """

    def __init__(self, masters, replicas):
        masters = tuple(tuple(tuple(expert) for expert in layer) for layer in masters)
        replicas = tuple(tuple(expert) for expert in replicas)
        if not masters or not masters[0] or not masters[0][0]:
            raise ValueError("Master layers/experts/components must be nonempty")
        self.layers = len(masters)
        self.master_count = len(masters[0])
        self.replica_capacity = len(replicas)
        components = len(masters[0][0])
        if components != 2:
            raise ValueError("Weight overlap requires FC1 and FC2")
        if self.replica_capacity > self.master_count:
            raise ValueError("Replica capacity must not exceed master count")
        if any(len(layer) != self.master_count for layer in masters):
            raise ValueError("Master counts differ across local layers")
        all_experts = [expert for layer in masters for expert in layer] + list(replicas)
        if any(len(expert) != components for expert in all_experts):
            raise ValueError("Component counts differ across experts")
        template = masters[0][0]
        if any(not isinstance(t, torch.Tensor) for expert in all_experts for t in expert):
            raise ValueError("Weight components must be tensors")
        device = template[0].device
        schema = tuple((t.numel() * t.element_size(), t.dtype) for t in template)
        if any(nbytes <= 0 for nbytes, _ in schema):
            raise ValueError("Weight components must be nonempty")
        for expert in all_experts:
            for index, tensor in enumerate(expert):
                if not tensor.is_contiguous() or tensor.device != device or tensor.is_meta:
                    raise ValueError("Weights must be materialized contiguous tensors on one device")
                if (tensor.numel() * tensor.element_size(), tensor.dtype) != schema[index]:
                    raise ValueError("All experts must have equal component payloads/dtypes")
        self.component_layout = schema
        self.device = device
        windows, window_ids, occupied = [], {}, {}

        def describe(tensor):
            storage = tensor.untyped_storage()
            key = (storage.data_ptr(), storage.nbytes())
            if key not in window_ids:
                window_ids[key] = len(windows)
                byte_view = torch.empty(0, dtype=torch.uint8, device=device)
                byte_view.set_(storage, 0, (storage.nbytes(),), (1,))
                windows.append(byte_view)
            window = window_ids[key]
            offset = tensor.storage_offset() * tensor.element_size()
            size = tensor.numel() * tensor.element_size()
            if offset < 0 or size > storage.nbytes() - offset:
                raise ValueError("Weight byte range exceeds allocation")
            for begin, end in occupied.get(window, ()):
                if offset < end and begin < offset + size:
                    raise ValueError("Master/replica operand ranges must not overlap")
            occupied.setdefault(window, []).append((offset, offset + size))
            return (window, offset, size)

        master_ranges = [[[describe(tensor) for tensor in expert] for expert in layer]
                         for layer in masters]
        replica_ranges = [[describe(tensor) for tensor in expert] for expert in replicas]
        # CPU setup metadata is transferred once by the native transport wrapper.
        self.master_ranges = torch.tensor(master_ranges, dtype=torch.int64)
        self.replica_ranges = torch.tensor(replica_ranges, dtype=torch.int64).reshape(
            self.replica_capacity, components, 3)
        self.windows = tuple(windows)


class WeightSync:
    def __init__(self, book: ExpertWeightAddressBook, *, group):
        if book.device.type != "cuda":
            raise ValueError("Weight overlap requires CUDA weights")

        ranks = group.size()
        digest = hashlib.sha256(repr(book.component_layout).encode()).digest()
        layout_id = int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)
        schema = torch.tensor([book.layers, book.master_count, book.replica_capacity,
                               len(book.windows), layout_id], dtype=torch.int64, device=book.device)
        schemas = torch.empty((ranks, schema.numel()), dtype=torch.int64, device=book.device)
        dist.all_gather_into_tensor(schemas.view(-1), schema, group=group)
        if not schemas.eq(schema).all().item():
            raise ValueError("Expert weight layouts differ across EP ranks")

        local_ranges = book.master_ranges.to(book.device)
        global_ranges = torch.empty((ranks, *local_ranges.shape), dtype=torch.int64, device=book.device)
        dist.all_gather_into_tensor(global_ranges.view(-1), local_ranges.view(-1), group=group)
        self.scheduler = WeightScheduler(ranks, ranks * book.master_count, book.replica_capacity,
                                         device=book.device)
        comm = group._get_backend(book.device)._comm_ptr()
        extension = load_extension('weight_copy')
        self.native = extension.ExpertWeightRuntime(comm, list(book.windows), global_ranges,
                                                     book.replica_ranges.to(book.device))

    def begin(self, layer, schedule, *, after_dispatch=False, backward=False):
        """Start at FC2 for backward. A preceding dispatch can order all EP ranks."""
        self.native.begin(layer, schedule.tasks, schedule.control, schedule.owner_locations,
                          schedule.ready.cuda_event, after_dispatch, backward)

    def start_fc2(self):
        self.native.start_fc2()

    def ready_signal(self, component):
        return self.native.ready_signal(component)

    def finish(self):
        self.native.finish()

    def before_master_write(self):
        self.native.wait_sources()

    def close(self):
        self.native.close()
