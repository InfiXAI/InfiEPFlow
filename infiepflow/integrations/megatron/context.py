# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Checkpoint-owned replay of online MoE plans, independent of CUDA/autograd.

The planner factory must return an owned snapshot, not reusable CUDA workspace.
This module retains opaque plan objects; it does not cache replica weights or
router probabilities. Context identity includes the master weight version.

Scopes form a tree because full-layer checkpointing can contain selective MoE
checkpointing. Re-entering a nested checkpoint while replaying its parent must
consume its original child tape, even though that nested forward is no-grad.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Callable, Hashable, Iterator, Optional, TypeVar


T = TypeVar("T")
_enabled = False


@dataclass
class PlanTape:
    """Plans owned by one autograd checkpoint, independent of other microbatches."""

    entries: list = field(default_factory=list)
    complete: bool = False


@dataclass
class _Scope:
    tape: PlanTape
    replay: bool
    cursor: int = 0

    def take(self, identity: tuple) -> Any:
        if self.cursor >= len(self.tape.entries):
            raise RuntimeError("infiepflow recompute made more plan/checkpoint calls than forward")
        recorded_identity, value = self.tape.entries[self.cursor]
        if recorded_identity != identity:
            raise RuntimeError(
                "infiepflow recompute identity mismatch: "
                f"expected {recorded_identity!r}, got {identity!r}"
            )
        self.cursor += 1
        return value


_scope: ContextVar[Optional[_Scope]] = ContextVar("infiepflow_checkpoint_scope", default=None)


def set_enabled(enabled: bool) -> None:
    """Configure during model initialization, before any outstanding training step."""
    global _enabled
    if _scope.get() is not None:
        raise RuntimeError("Cannot change infiepflow capture enablement inside an active checkpoint")
    _enabled = bool(enabled)


@contextmanager
def _enter(tape: PlanTape, replay: bool) -> Iterator[PlanTape]:
    if replay and not tape.complete:
        raise RuntimeError("infiepflow cannot replay a checkpoint that did not complete")
    current = _Scope(tape, replay)
    token = _scope.set(current)
    try:
        yield tape
        if replay:
            if current.cursor != len(tape.entries):
                raise RuntimeError("infiepflow recompute left unconsumed forward plans/checkpoints")
        else:
            tape.complete = True
    finally:
        # Also restore the enclosing scope on solver/user exceptions. An aborted
        # recording remains incomplete; a failed replay does not mutate its tape.
        _scope.reset(token)


@contextmanager
def checkpoint_forward() -> Iterator[Optional[PlanTape]]:
    """Record new plans, or replay a child when called inside a parent replay."""
    parent = _scope.get()
    if parent is None and not _enabled:
        yield None
        return
    replay = parent is not None and parent.replay
    if replay:
        tape = parent.take(("checkpoint",))
    else:
        tape = PlanTape()
        if parent is not None:
            parent.tape.entries.append((("checkpoint",), tape))
    with _enter(tape, replay):
        yield tape


@contextmanager
def checkpoint_replay(tape: Optional[PlanTape]) -> Iterator[None]:
    """Restore the tape belonging to this exact autograd checkpoint invocation."""
    if tape is None:
        yield
        return
    with _enter(tape, True):
        yield


def get_or_create_plan(
    layer_key: Hashable, weight_version: int, factory: Callable[[], T]
) -> T:
    """Record a plan during forward and reuse it during recomputation.

    Each invocation has its own entry, including repeated calls to a shared
    layer. The factory snapshots the GPU buffers required by the plan.
    """
    current = _scope.get()
    identity = ("plan", layer_key, weight_version)
    if current is not None and current.replay:
        return current.take(identity)
    plan = factory()
    if current is not None:
        current.tape.entries.append((identity, plan))
    return plan
