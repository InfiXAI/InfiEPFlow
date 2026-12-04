"""Cross-layer replica storage and persistent TE operands, never optimizer params."""
from contextlib import contextmanager
from math import prod

import torch


class WeightResidency:
    """Host identity only; the owner must additionally order CUDA stream events."""

    def __init__(self):
        self.layer = self.version = self.plan = None

    def matches(self, layer, version, plan):
        return self.layer == layer and self.version == version and self.plan is plan

    def mark(self, layer, version, plan):
        self.layer, self.version, self.plan = layer, version, plan


class GradReadyGate:
    """Defer DDP readiness until replica contributions have a GPU completion fence.

    TE writes fused master gradients before returning input gradients, but the
    Python ordering of input and parameter autograd callbacks is not guaranteed.
    Both callback orders therefore share this gate. A fresh backward begins only
    after the prior invocation's reduction has been fenced by the runtime.
    """

    def __init__(self, dispatch=None):
        self.active = False
        self.callbacks = []
        self.wait = None
        self.dispatch = dispatch if dispatch is not None else lambda callback: callback()

    def begin(self):
        if self.active or self.callbacks:
            raise RuntimeError("Overlapping backward invocations for one infiepflow layer")
        self.active, self.wait = True, None

    def defer(self, callback):
        if self.active:
            self.callbacks.append(callback)
        else:
            if self.wait is not None:
                self.wait()
                self.wait = None
            self.dispatch(callback)

    def finish(self, wait):
        if not self.active:
            raise RuntimeError("infiepflow gradient gate finished without a backward")
        self.active, self.wait = False, wait
        callbacks, self.callbacks = self.callbacks, []
        if callbacks:
            # All readiness callbacks use the same stream.
            wait()
            self.wait = None
            for callback in callbacks:
                self.dispatch(callback)


class ReplicaArena:
    """One BF16 weight bank and one FP32 wgrad bank shared by compatible layers.

    Replica operands are ordinary leaf tensors installed once per layer after
    transport registers final gradient storage. Every invocation reuses them.
    Neither named_parameters nor state_dict ever includes replica storage.
    Master parameter allocations and their optimizer/main_grad views stay put.
    """

    def __init__(self, slots, fc1_shape, fc2_shape, dtype, device, *,
                 registered_weights=False, allocate_gradients=True):
        self.slots = slots
        self.shapes = (tuple(fc1_shape), tuple(fc2_shape))
        self.sizes = tuple(prod(shape) for shape in self.shapes)
        if registered_weights:
            from .registered_storage import allocate_parameter_buffer
            self.weights = allocate_parameter_buffer(slots * sum(self.sizes), dtype=dtype,
                                                     device=device).view(slots, sum(self.sizes))
        else:
            self.weights = torch.empty((slots, sum(self.sizes)), dtype=dtype, device=device)
        # Training installs the final registered FP32 bank before binding TE.
        self.grads = torch.zeros_like(self.weights, dtype=torch.float32) if allocate_gradients else None
        self._in_forward = False
        self._bindings = {}

    def bind(self, experts):
        """Cold setup after transport initialization; no replica Parameters.

        The plain Tensor attributes share the arena allocation but have separate
        autograd leaves per layer. Keep num_gemms at the master count outside
        compute, including TE checkpoint/state-dict construction.
        """
        if self._in_forward:
            raise RuntimeError("Cannot bind replicas during an arena forward")
        if self.grads is None:
            raise RuntimeError("Registered gradient storage must be installed before binding replicas")
        if experts in self._bindings:
            raise ValueError("infiepflow replica operands already bound")
        if experts.num_local_experts != self.slots:
            raise ValueError("infiepflow arena expects replica budget equal to master count")
        modules = (experts.linear_fc1, experts.linear_fc2)
        for module, shape in zip(modules, self.shapes):
            if module.num_gemms != self.slots or tuple(module.weight0.shape) != shape:
                raise ValueError("infiepflow TE expert geometry mismatch")
            if hasattr(module, f"weight{self.slots}"):
                raise ValueError("infiepflow refuses to overwrite existing expert operands")
        installed = []
        try:
            for slot in range(self.slots):
                offset = 0
                for module, shape, size in zip(modules, self.shapes, self.sizes):
                    operand = self.weights[slot, offset:offset + size].view(shape).detach()
                    operand.requires_grad_(True)
                    operand.main_grad = self.grads[slot, offset:offset + size].view(shape)
                    # No grad_added_to_main_grad attribute: fused TE writes
                    # directly to main_grad and returns no dummy leaf gradient.
                    index = slot + self.slots
                    setattr(module, f"weight{index}", operand)
                    setattr(module, f"bias{index}", None)
                    installed.append((module, index))
                    offset += size
        except BaseException:
            for module, index in installed:
                delattr(module, f"weight{index}")
                delattr(module, f"bias{index}")
            raise
        self._bindings[experts] = (modules, self.weights, self.grads)

    @contextmanager
    def operands(self, experts):
        """Switch only scalar TE geometry; no tensor construction or attributes."""
        if self._in_forward:
            raise RuntimeError("Concurrent infiepflow arena forward is unsupported")
        if experts not in self._bindings:
            raise RuntimeError("infiepflow operands must be bound before training")
        modules, weights, grads = self._bindings[experts]
        if weights is not self.weights or grads is not self.grads:
            raise RuntimeError("infiepflow arena storage changed after operand binding")
        self._in_forward = True
        try:
            for module in modules:
                module.num_gemms = 2 * self.slots
            experts.num_local_experts = 2 * self.slots
            yield
        finally:
            experts.num_local_experts = self.slots
            for module in modules:
                module.num_gemms = self.slots
            self._in_forward = False
