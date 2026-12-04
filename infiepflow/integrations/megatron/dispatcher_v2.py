# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Expanded ElasticBuffer transport for the Flex MoE dispatcher.

Routing remains logical. Each autograd context owns its original buffer/handle;
the shared transport scratch is serialized by DeepEP's communication stream.
"""
import os
from types import SimpleNamespace

import torch

# DeepEP v2 WorkspaceLayout bounds the combined master and replica slots.
MAX_PHYSICAL_EXPERTS_PER_RANK = 256

_buffers = {}


def pack_routing(routing_map, probs, topk, experts_per_rank=None, *, dropless=False,
                 route_order='v1'):
    """Pack selected experts without treating zero probability as an absent route."""
    if routing_map.shape != probs.shape or routing_map.ndim != 2:
        raise ValueError('routing_map and probs must have matching [tokens, experts] shapes')
    if routing_map.dtype != torch.bool or not 0 < topk <= min(32, probs.shape[1]):
        raise ValueError('DeepEP v2 requires bool routing and top-k in [1, min(32, experts)]')
    if route_order not in ('v1', 'topk'):
        raise ValueError('DeepEP v2 route order must be v1 or topk')
    if dropless:
        torch._assert_async((routing_map.sum(dim=-1) == topk).all(),
                            'infiepflow dropless routing requires exactly top-k experts')
    else:
        torch._assert_async((routing_map.sum(dim=-1) <= topk).all(), 'routing exceeds top-k')
    scores = probs.detach().masked_fill(~routing_map, float('-inf'))
    indices = torch.topk(scores, topk, dim=-1).indices
    if experts_per_rank is not None and route_order == 'v1':
        if experts_per_rank <= 0 or probs.shape[1] % experts_per_rank:
            raise ValueError('experts_per_rank must evenly partition experts')
        # V1 sums GPU ranks ascending; fused TE mask-map unpermute sums local
        # expert rows descending. ElasticBuffer reduces in packed top-k order.
        # Match both orders without changing the selected experts or weights.
        rank = indices // experts_per_rank
        local = indices % experts_per_rank
        key = rank * experts_per_rank + (experts_per_rank - 1 - local)
        indices = indices.gather(1, key.argsort(dim=-1))
    valid = routing_map.gather(1, indices)
    weights = probs.gather(1, indices).masked_fill(~valid, 0)
    return indices.masked_fill(~valid, -1), weights


def _get_buffer(x, topk, group, capacity, deterministic):
    """Negotiate capacity once; reuse scratch across layers and microbatches."""
    from deep_ep import ElasticBuffer

    key = (group, x.device.index, x.shape[1], topk, capacity, deterministic)
    if key not in _buffers:
        # Source counts can differ. All ranks must construct the same buffer size.
        metadata = torch.tensor([len(x), x.shape[1], topk, capacity, int(deterministic)],
                                dtype=torch.int64, device=x.device)
        gathered = [torch.empty_like(metadata) for _ in range(group.size())]
        torch.distributed.all_gather(gathered, metadata, group=group)
        settings = torch.stack(gathered).cpu().tolist()
        if any(row[1:] != settings[0][1:] for row in settings):
            raise ValueError('DeepEP v2 buffer configuration must match across the communication group')
        max_tokens = max(max(row[0] for row in settings), 1)
        if capacity and max_tokens > capacity:
            raise ValueError('Input exceeds moe_deepep_v2_max_tokens_per_rank')
        _buffers[key] = ElasticBuffer(group, num_max_tokens_per_rank=capacity or max_tokens,
            hidden=x.shape[1], num_topk=topk, deterministic=deterministic,
            allow_multiple_reduction=True, explicitly_destroy=True)
    buffer = _buffers[key]
    if len(x) > buffer.num_max_tokens_per_rank:
        raise ValueError('DeepEP v2 input grew beyond negotiated capacity; set '
                         'moe_deepep_v2_max_tokens_per_rank to the maximum source token count')
    return buffer


def destroy_buffers():
    """Collectively release v2 buffers after all forward/backward work has finished.

    Call before destroying communication groups when reusing a Python process.
    """
    for buffer in _buffers.values():
        buffer.destroy()
    _buffers.clear()


def _options(async_finish, allocate_on_comm_stream):
    from deep_ep.utils import EventHandle

    if os.environ.get('INFIEPFLOW_EP_ALLOCATE_ON_COMPUTE_STREAM') == '1':
        # EP still runs on its communication stream. With no previous_event,
        # DeepEP orders comm after the caller stream; _wait orders the consumer
        # after comm. Caller-owned storage can then recycle on the GEMM stream
        # without accumulating cross-stream pending frees across PP layers.
        return dict(previous_event=None, async_with_compute_stream=async_finish,
                    allocate_on_comm_stream=False)
    allocate = async_finish or allocate_on_comm_stream
    return dict(previous_event=EventHandle() if allocate else None,
                async_with_compute_stream=async_finish, allocate_on_comm_stream=allocate)


def _wait(event, async_finish):
    if async_finish:
        # Keep EventOverlap itself: it may hold deterministic sorting hooks.
        event.current_stream_wait()


class FusedDispatchV2(torch.autograd.Function):
    """Dispatch hidden states and probabilities directly to expert-major rows."""

    @staticmethod
    def forward(ctx, x, indices, probs, num_experts, group, num_sms, capacity,
                async_finish, allocate_on_comm_stream, deterministic, precomputed_counts):
        if x.dtype != torch.bfloat16:
            raise ValueError('DeepEP v2 expanded Megatron backend currently requires BF16 hidden states')
        buffer = _get_buffer(x, indices.shape[1], group, capacity, deterministic)
        early = {} if precomputed_counts is None else dict(
            precomputed_counts=precomputed_counts.host,
            counts_ready_event=precomputed_counts.ready)
        recv, _, recv_probs, handle, event = buffer.dispatch(
            x, topk_idx=indices, topk_weights=probs, num_experts=num_experts,
            num_sms=num_sms, expert_alignment=1, do_expand=True, do_cpu_sync=precomputed_counts is None,
            **early, **_options(async_finish, allocate_on_comm_stream))
        _wait(event, async_finish)
        state = SimpleNamespace(buffer=buffer, handle=handle, num_sms=num_sms)
        ctx.state = state
        ctx.async_finish = async_finish
        ctx.allocate_on_comm_stream = allocate_on_comm_stream
        ctx.recv_shape, ctx.dtype, ctx.device = recv.shape, recv.dtype, recv.device
        ctx.set_materialize_grads(False)
        # DeepEP has waited for this earlier D2H event, not payload completion.
        counts = (precomputed_counts.host if precomputed_counts is not None else
                  torch.tensor(handle.num_recv_tokens_per_expert_list, dtype=torch.int64))
        ctx.mark_non_differentiable(counts)
        return recv, recv_probs, counts, state

    @staticmethod
    def backward(ctx, grad_x, grad_probs, grad_counts, grad_state):
        if grad_x is None:
            grad_x = torch.zeros(ctx.recv_shape, dtype=ctx.dtype, device=ctx.device)
        state = ctx.state
        dx, dp, event = state.buffer.combine(
            grad_x.contiguous(), state.handle,
            topk_weights=grad_probs.contiguous().float() if grad_probs is not None else None,
            num_sms=state.num_sms, **_options(ctx.async_finish, ctx.allocate_on_comm_stream))
        _wait(event, ctx.async_finish)
        return dx, None, dp, None, None, None, None, None, None, None, None


class FusedCombineV2(torch.autograd.Function):
    """Reduce already weighted expert outputs back to source token order."""

    @staticmethod
    def forward(ctx, x, state, async_finish, allocate_on_comm_stream):
        result, _, event = state.buffer.combine(
            x, state.handle, num_sms=state.num_sms,
            **_options(async_finish, allocate_on_comm_stream))
        _wait(event, async_finish)
        ctx.state = state
        ctx.async_finish = async_finish
        ctx.allocate_on_comm_stream = allocate_on_comm_stream
        return result

    @staticmethod
    def backward(ctx, grad_output):
        state = ctx.state
        dx, _, _, _, event = state.buffer.dispatch(
            grad_output.contiguous(), handle=state.handle, num_sms=state.num_sms,
            do_expand=True, do_cpu_sync=False,
            **_options(ctx.async_finish, ctx.allocate_on_comm_stream))
        _wait(event, ctx.async_finish)
        return dx, None, None, None


def fused_dispatch_v2(x, indices, probs, num_experts, group, num_sms=20, capacity=0,
                      async_finish=True, allocate_on_comm_stream=True, deterministic=False,
                      precomputed_counts=None):
    """Return expanded hidden/probs, CPU expert counts, and an opaque combine state."""
    return FusedDispatchV2.apply(x.contiguous(), indices.contiguous(), probs.float().contiguous(),
        num_experts, group, num_sms, capacity, async_finish, allocate_on_comm_stream, deterministic,
        precomputed_counts)


def fused_combine_v2(x, state, async_finish=True, allocate_on_comm_stream=True):
    """Probability weighting is performed by Megatron experts, not by this wrapper."""
    return FusedCombineV2.apply(x.contiguous(), state, async_finish, allocate_on_comm_stream)


class DeepEPV2Manager:
    """ElasticBuffer dispatches directly into the layout consumed by grouped GEMM."""

    def __init__(self, group, num_local_experts, router_topk, num_experts, config):
        try:
            from deep_ep import ElasticBuffer  # noqa: F401
        except ImportError as exc:
            raise ImportError('deepep_v2 requires DeepEP v2 with ElasticBuffer support') from exc
        self.group = group
        self.num_local_experts = num_local_experts
        self.router_topk = router_topk
        self.num_experts = num_experts
        # Router dimensions remain logical even when dispatch uses replica slots.
        self.num_physical_experts = num_experts
        self.route_mapper = None
        self.precomputed_dispatch_counts = None
        self.config = config
        self.handle = None

    def set_route_mapper(self, mapper, num_physical_experts):
        """Install an online physical assignment callback before training.

        The callback receives packed logical IDs and differentiable edge
        probabilities in edge order. Autograd owns its dispatch handle for
        each microbatch.
        """
        if (not callable(mapper) or num_physical_experts < self.num_experts
                or num_physical_experts % self.group.size()):
            raise ValueError('Invalid DeepEP v2 physical route mapping')
        self.route_mapper = mapper
        self.num_physical_experts = num_physical_experts

    def setup_metadata(self, routing_map, probs):
        n = routing_map.shape[0]
        self.token_indices, self.token_probs = pack_routing(
            routing_map.reshape(n, self.num_experts), probs.reshape(n, self.num_experts),
            self.router_topk, experts_per_rank=self.num_local_experts,
            dropless=self.route_mapper is not None,
            route_order=self.config.moe_deepep_v2_route_order)
        if self.route_mapper is not None:
            self.token_indices, self.token_probs = self.route_mapper(
                self.token_indices, self.token_probs)

    def dispatch(self, hidden_states, async_finish=True, allocate_on_comm_stream=True):
        hidden_states, probs, self.tokens_per_expert, self.handle = fused_dispatch_v2(
            hidden_states, self.token_indices, self.token_probs, self.num_physical_experts, self.group,
            num_sms=self.config.moe_deepep_num_sms,
            capacity=self.config.moe_deepep_v2_max_tokens_per_rank,
            async_finish=async_finish, allocate_on_comm_stream=allocate_on_comm_stream,
            deterministic=torch.are_deterministic_algorithms_enabled(),
            precomputed_counts=self.precomputed_dispatch_counts)
        self.dispatched_probs = probs.to(torch.float64) if self.config.moe_router_dtype == 'fp64' else probs
        return hidden_states

    def combine(self, hidden_states, async_finish=True, allocate_on_comm_stream=True):
        result = fused_combine_v2(hidden_states, self.handle, async_finish, allocate_on_comm_stream)
        self.handle = None  # Autograd retains the original handle for each microbatch.
        return result

    def get_permuted_hidden_states_by_experts(self, hidden_states):
        return hidden_states, self.dispatched_probs

    def get_restored_hidden_states_by_experts(self, hidden_states):
        return hidden_states

    def get_number_of_tokens_per_expert(self):
        return self.tokens_per_expert

