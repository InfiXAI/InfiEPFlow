"""Training orchestration for online placement, shared replicas and EP overlap.

The checkpoint tape owns invocation frames. The shared arena owns only the
currently resident weights and in-flight replica gradients, never a layer cache.
"""
from dataclasses import dataclass
from contextlib import contextmanager, nullcontext
import os

import torch

from .storage.arena import GradReadyGate, ReplicaArena, WeightResidency
from .planner import Planner, PlannerConfig
from .communication.transport import NCCLTransport
from .storage.frame_storage import FrameStorage, frame_storage_enabled, layer_storage_slots


class _FinishExpertBackward(torch.autograd.Function):
    """Release replica wgrad only after the dispatch input gradient is ready."""
    @staticmethod
    def forward(ctx, tensor, runtime, frame):
        ctx.runtime, ctx.frame = runtime, frame
        return tensor

    @staticmethod
    def backward(ctx, grad):
        ctx.runtime.finish_backward(ctx.frame)
        return grad, None, None


class _BeginExpertBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor, runtime, frame):
        ctx.runtime, ctx.frame = runtime, frame
        return tensor

    @staticmethod
    def backward(ctx, grad):
        ctx.runtime.begin_backward(ctx.frame)
        return grad, None, None


@dataclass
class Frame:
    plan: object
    version: int
    overlap_schedule: object = None
    dispatch_counts: object = None
    storage_lease: object = None
    backward_copy: bool = False

    def validate_storage(self):
        if self.storage_lease is not None:
            self.storage_lease.validate()


class LayerRuntime:
    def __init__(self, owner, layer, layer_key):
        self.owner, self.layer, self.layer_key = owner, layer, layer_key
        self.grad_completion = None
        self.weights = tuple(tuple(getattr(module, f"weight{i}") for i in range(owner.arena.slots))
                             for module in (layer.experts.linear_fc1, layer.experts.linear_fc2))
        self.master_parameters = tuple(weight for component in self.weights for weight in component)
        for shard in self.weights:
            for weight in shard:
                if (not hasattr(weight, "main_grad") or weight.main_grad.dtype != torch.float32
                        or not weight.is_contiguous() or not weight.main_grad.is_contiguous()
                        or weight.main_grad.shape != weight.shape):
                    raise ValueError("infiepflow requires initialized FP32 master main_grad buffers")
        self.grad_binding = owner.transport.bind_master_grads(
            [weight.main_grad.data_ptr() for pair in zip(*self.weights) for weight in pair])
        self.gate = GradReadyGate(dispatch=owner.dispatch_grad_ready)
        for shard in self.weights:
            for weight in shard:
                weight._infiepflow_grad_ready = self.gate
        owner.arena.bind(layer.experts)
        self.frame = None
        self.storage = None
        self.counts = dict(planner=0, forward_copy=0, backward=0)
        layer.token_dispatcher._comm_manager.set_route_mapper(self.map, 2 * owner.config.experts)

    @torch.compiler.disable
    def map(self, logical, probabilities):
        # Called inside Megatron's compiled dispatch_preprocess. CUDA Graph
        # replay, checkpoint-tape mutation and NCCL host scheduling are eager
        # orchestration, not operations for Inductor to trace or specialize.
        from .integrations.megatron.context import get_or_create_plan

        fresh_plan = False

        def solve():
            nonlocal fresh_plan
            fresh_plan = True
            self.counts["planner"] += 1
            slot = getattr(self, 'storage', None)
            # Evaluation has no backward retirement. Check module mode, not
            # grad mode: checkpoint original forwards intentionally use no_grad.
            if slot is not None and not self.layer.training:
                slot = None
            lease = slot.acquire(torch.cuda.current_stream(self.owner.device)) if slot is not None else None
            saved = (self.owner.planner(logical, out=slot.plan) if lease is not None
                     else self.owner.planner(logical))
            # Start the count D2H before preparing the weight schedule.
            dispatch_counts = None
            if self.owner.early_dispatch is not None:
                dispatch_counts = self.owner.early_dispatch.capture(
                    saved.slot_counts, out=slot.counts if lease is not None else None)
            frame = Frame(saved, self.owner.version,
                          dispatch_counts=dispatch_counts, storage_lease=lease)
            frame.overlap_schedule = self.owner.overlap.prepare_schedule(
                self.layer_key, frame, out=slot.schedule if lease is not None else None)
            return frame

        self.frame = get_or_create_plan(self.layer_key, self.owner.version, solve)
        self.frame.validate_storage()
        self.layer.token_dispatcher._comm_manager.precomputed_dispatch_counts = self.frame.dispatch_counts
        if fresh_plan:
            physical = self.frame.plan.physical
        else:
            physical, probabilities = self.frame.plan.map_routes(logical, probabilities)
        self.owner.overlap.prepare_invocation(self, self.frame)
        return physical, probabilities

    def before_dispatch(self, hidden):
        if self.frame is None:
            raise RuntimeError("infiepflow dispatch has no routing frame")
        # In backward this node runs AFTER FusedDispatchV2.backward has queued
        # its communication completion wait. The reducer inherits that wait
        # through stream.wait_stream, while attention stays on the compute stream.
        return _FinishExpertBackward.apply(hidden, self, self.frame)

    def compute(self, hidden, tokens_per_expert, probabilities):
        if self.frame is None:
            raise RuntimeError("infiepflow expert computation has no routing frame")
        frame = self.frame
        if torch.is_grad_enabled() and not hidden.requires_grad:
            raise ValueError("infiepflow training requires a differentiable expert input")
        packed_mlp = getattr(self, 'packed_mlp', None)
        # Prepared MLP still calls PackedLinear.forward, including its per-expert
        # readiness override. It must retain the same copy/consumer lifetime.
        operands = (nullcontext() if packed_mlp is not None else
                    self.owner.arena.operands(self.layer.experts))
        with self.owner.overlap.invocation(self, frame), operands:
            output, bias = self.layer.experts(hidden, tokens_per_expert, probabilities)
        return _BeginExpertBackward.apply(output, self, frame), bias

    def begin_backward(self, frame):
        frame.validate_storage()
        owner = self.owner
        if frame.version != owner.version:
            raise RuntimeError("infiepflow backward crosses an optimizer update")
        owner.transport.wait()
        self.gate.begin()
        if not owner.resident.matches(self.layer_key, frame.version, frame):
            owner.overlap.begin_backward(self, frame)
            frame.backward_copy = True

    def finish_backward(self, frame):
        owner = self.owner
        lease = frame.storage_lease
        if lease is not None:
            lease.validate()
        if frame.backward_copy:
            owner.overlap.finish_backward(self, frame)
            frame.backward_copy = False
        completion = owner.transport.reduce(frame.plan, self.grad_binding)
        # DDP's bucket readiness is dispatched on a separate stream. Waiting on
        # the training stream here would prevent attention/wgrad overlap.
        self.grad_completion = completion
        self.gate.finish(lambda: owner.grad_ready_stream.wait_event(completion))
        self.counts["backward"] += 1
        if lease is not None:
            lease.slot.retire(lease, completion)


def validate_ddp_configuration(modules):
    for module in modules:
        if module.ddp_config.num_distributed_optimizer_instances != 1:
            # Multi-instance DDP switches to a communication stream that waits
            # only on the default stream, losing our replica completion fence.
            raise ValueError("infiepflow currently requires a single distributed optimizer instance")


class TrainingRuntime:
    def __init__(self, layers, group, config, tokens, model):
        from .integrations.megatron.context import set_enabled
        from .integrations.megatron.dispatcher_v2 import MAX_PHYSICAL_EXPERTS_PER_RANK

        if not getattr(config, 'moe_infiepflow_weight_overlap', False):
            raise ValueError('infiepflow requires --moe-infiepflow-weight-overlap')
        if not getattr(config, 'moe_infiepflow', False):
            raise ValueError('Weight overlap requires infiepflow')
        ep = group.size()
        self.config = PlannerConfig(ranks=ep, experts=config.num_moe_experts,
                                    topk=config.moe_router_topk, tokens=tokens,
                                    max_load_cap=config.moe_infiepflow_max_load_cap,
                                    inter_node_cost=config.moe_infiepflow_inter_node_cost)
        physical_slots = 2 * self.config.replica_slots
        if physical_slots > MAX_PHYSICAL_EXPERTS_PER_RANK:
            raise ValueError(f'EP{ep} with {self.config.experts} logical experts needs {physical_slots} '
                             f'physical slots per rank. DeepEP v2 supports up to {MAX_PHYSICAL_EXPERTS_PER_RANK}.')
        # GEMM consumes and recycles dispatch outputs on the caller stream.
        os.environ.setdefault('INFIEPFLOW_EP_ALLOCATE_ON_COMPUTE_STREAM', '1')
        self.storage_pool_enabled = frame_storage_enabled(config)
        first = layers[0].experts
        self.device = first.linear_fc1.weight0.device
        if torch.cuda.get_device_capability(self.device) != (9, 0):
            raise ValueError('Weight overlap currently requires Hopper SM90 GPUs')
        self.early_dispatch = None
        import deep_ep
        if getattr(deep_ep._C, 'supports_precomputed_dispatch_counts', False):
            from .planner.slot_counts import EarlyDispatchCounts
            self.early_dispatch = EarlyDispatchCounts(self.device, rank=group.rank(), ranks=ep)
        self.version = 0
        self.successful_updates = 0
        self.ddp = [module for chunk in model for module in chunk.modules()
                    if hasattr(module, 'finish_param_sync_for_params')]
        validate_ddp_configuration(self.ddp)
        # DDP's optional norm validation reads a GPU scalar on the host. A CUDA
        # side stream alone cannot prevent that read from blocking autograd.
        self.defer_grad_ready_checks = any(
            getattr(module.ddp_config, 'check_for_nan_in_grad', False)
            or getattr(module.ddp_config, 'check_for_large_grads', False)
            for module in self.ddp)
        self._grad_ready_callbacks = []
        self._grad_ready_queued = False
        self._backward_scope_depth = 0
        self.resident = WeightResidency()
        self.arena = ReplicaArena(self.config.replica_slots, first.linear_fc1.weight0.shape,
                                  first.linear_fc2.weight0.shape, torch.bfloat16, self.device,
                                  registered_weights=True, allocate_gradients=False)
        self.planner = Planner(self.config, group, self.device)
        self.transport = NCCLTransport(group, self.arena)
        self.grad_ready_stream = torch.cuda.Stream(device=self.device)
        self.layers = []
        for layer in layers:
            for linear in (layer.experts.linear_fc1, layer.experts.linear_fc2):
                if not linear.fuse_wgrad_accumulation:
                    raise ValueError("infiepflow requires TE fused wgrad accumulation")
            runtime = LayerRuntime(self, layer, layer.layer_number)
            layer.infiepflow_runtime = runtime
            self.layers.append(runtime)
        self.grad_owners = {
            id(weight): runtime for runtime in self.layers
            for shard in runtime.weights for weight in shard
        }
        from .gemm.cached_gemm import initialize_training_cache
        from .gemm.mlp import PackedMLP
        linears = [linear for layer in layers for linear in (layer.experts.linear_fc1, layer.experts.linear_fc2)]
        self.gemm = initialize_training_cache(self.config, [tuple(linear.weight0.shape) for linear in linears])
        self.gemm.install_packed(linears, self.config.replica_slots)
        for runtime in self.layers:
            runtime.packed_mlp = PackedMLP.create(runtime.layer.experts, self.gemm)
            if runtime.packed_mlp is not None:
                runtime.packed_mlp.install()
        from .overlap.forward_overlap import ForwardOverlap
        self.overlap = ForwardOverlap(self, group)
        if self.storage_pool_enabled:
            for layer in self.layers:
                layer.storage = FrameStorage.allocate(self)
        set_enabled(True)

    def storage_stats(self):
        slots = [dict(layer=layer.layer_key, slot=index, **storage.stats())
                 for layer in self.layers
                 for index, storage in enumerate(layer_storage_slots(layer))]
        return dict(enabled=self.storage_pool_enabled, slots=slots,
                    device_bytes=sum(s['device_bytes'] for s in slots),
                    pinned_cpu_bytes=sum(s['pinned_cpu_bytes'] for s in slots),
                    acquisitions=sum(s['acquisitions'] for s in slots),
                    reuses=sum(s['reuses'] for s in slots),
                    fallbacks=sum(s['fallbacks'] for s in slots),
                    retirements=sum(s['retirements'] for s in slots))

    @contextmanager
    def backward_scope(self):
        """Drain host checks after the entire microbatch, including checkpoint reentry.

        Enter from the pipeline schedule before autograd, and exit before its
        no_sync/last-microbatch state changes. Engine callbacks alone are unsafe:
        checkpoint backward creates an inner GraphTask that finishes before
        attention backward has even been submitted.
        """
        self._backward_scope_depth += 1
        try:
            yield
        except BaseException:
            self._grad_ready_callbacks.clear()
            self._grad_ready_queued = False
            raise
        else:
            if self._backward_scope_depth == 1:
                self._flush_grad_ready()
        finally:
            self._backward_scope_depth -= 1

    def dispatch_grad_ready(self, callback):
        if self.defer_grad_ready_checks:
            self._grad_ready_callbacks.append(callback)
            if not self._backward_scope_depth and not self._grad_ready_queued:
                self._grad_ready_queued = True
                # Fallback for standalone flat-autograd callers. Training uses
                # the explicit MBS scope so nested GraphTasks cannot flush early.
                torch.autograd.Variable._execution_engine.queue_callback(self._flush_grad_ready)
            return
        with torch.cuda.stream(self.grad_ready_stream):
            callback()

    def _flush_grad_ready(self):
        self._grad_ready_queued = False
        if not self._grad_ready_callbacks:
            return
        callbacks, self._grad_ready_callbacks = self._grad_ready_callbacks, []
        with torch.cuda.stream(self.grad_ready_stream):
            for callback in callbacks:
                callback()

    def wait_chunk_grads(self, parameters):
        """Import only this chunk's replica completions before DDP scales grads.

        Aligned pipeline synchronization calls DDP directly, bypassing the
        autograd readiness gate. These are device-side waits, not host fences.
        Each layer's latest event also covers its earlier reductions on the
        ordered transport stream; other chunks retain attention overlap.
        """
        owners = {}
        for parameter in parameters:
            layer = self.grad_owners.get(id(parameter))
            if layer is not None:
                owners[id(layer)] = layer
        stream = torch.cuda.current_stream(self.device)
        for layer in owners.values():
            if layer.gate.active:
                raise RuntimeError("Chunk gradient sync started before expert backward finished")
            if layer.grad_completion is not None:
                stream.wait_event(layer.grad_completion)

    def finish_grads(self):
        if self._grad_ready_queued or self._grad_ready_callbacks:
            raise RuntimeError('infiepflow grad-ready callbacks escaped their backward invocation')
        if any(storage.active for layer in getattr(self, 'layers', ())
               for storage in layer_storage_slots(layer)):
            raise RuntimeError('infiepflow optimizer reached a live Frame storage lease')
        self.transport.wait()
        torch.cuda.current_stream(self.device).wait_stream(self.grad_ready_stream)
        if self.overlap is not None:
            self.overlap.before_optimizer()

    def after_optimizer(self, successful):
        self.version += 1
        self.successful_updates += int(successful)
        self.resident = WeightResidency()

    def close(self):
        self._grad_ready_callbacks.clear()
        self._grad_ready_queued = False
        self.grad_ready_stream.synchronize()
        if self.overlap is not None:
            self.overlap.close()
        for layer in self.layers:
            packed_mlp = getattr(layer, 'packed_mlp', None)
            if packed_mlp is not None:
                packed_mlp.close()
        if self.gemm is not None:
            self.gemm.close()
        self.transport.close()
        self.planner.close()


_runtime = None


def initialize(model, config, tokens):
    from .integrations.megatron.dispatcher_v2 import DeepEPV2Manager

    global _runtime
    if config.context_parallel_size != 1:
        raise ValueError("infiepflow requires context parallel size 1 for fixed per-rank token counts")
    if config.tensor_model_parallel_size != 1 or config.expert_tensor_parallel_size != 1:
        raise ValueError("infiepflow requires tensor and expert tensor parallel sizes of 1")
    layers = [module for chunk in model for module in chunk.modules()
              if module.__class__.__name__ == "MoELayer"]
    if not layers or any(layer.experts.__class__.__name__ != "TEGroupedMLP" for layer in layers):
        raise ValueError("infiepflow requires TEGroupedMLP MoE layers")
    managers = [getattr(layer.token_dispatcher, '_comm_manager', None) for layer in layers]
    if any(not isinstance(manager, DeepEPV2Manager) for manager in managers):
        raise ValueError("infiepflow requires the flex token dispatcher with the deepep_v2 backend")
    group = managers[0].group
    _runtime = TrainingRuntime(layers, group, config, tokens, model)
    return _runtime


def finish_grads():
    if _runtime is not None:
        _runtime.finish_grads()


def wait_chunk_grads(parameters):
    if _runtime is None:
        raise RuntimeError("infiepflow chunk synchronization started before runtime initialization")
    _runtime.wait_chunk_grads(parameters)


def backward_scope():
    if _runtime is None:
        raise RuntimeError('infiepflow backward started before runtime initialization')
    return _runtime.backward_scope()


def after_optimizer(successful):
    if _runtime is not None:
        _runtime.after_optimizer(successful)


def close():
    global _runtime
    if _runtime is not None:
        _runtime.close()
        _runtime = None
        from .integrations.megatron.context import set_enabled
        set_enabled(False)
