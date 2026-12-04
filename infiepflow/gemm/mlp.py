"""BF16 weighted SwiGLU with shared expert counts for its two linears."""
import torch

from .packed_linear import check_global_mode


class _PreparedLinear:
    def __init__(self, module):
        self.module = module
        self.adapter = module._infiepflow_packed_linear

    def __call__(self, hidden, splits):
        module = self.module
        self.adapter.check_module_mode()
        first = None if module.disable_parameter_transpose_cache else module.is_first_microbatch
        output = self.adapter.prepared(hidden, splits, first)
        module.is_first_microbatch = False
        return output, None


class PackedMLP:
    @classmethod
    def create(cls, experts, cache):
        config = experts.config
        if (config.activation_func is not torch.nn.functional.silu or
                not config.gated_linear_unit or not config.bias_activation_fusion or
                any(getattr(config, name, False) for name in (
                    'fp8', 'fp4', 'use_te_activation_func', 'moe_apply_probs_on_input',
                    'log_max_swiglu_act', 'activation_func_fp8_input_store')) or
                any(getattr(experts, name, False) for name in (
                    'activation_recompute', 'offload_expert_fc1', 'offload_moe_act'))):
            return None
        linears = (experts.linear_fc1, experts.linear_fc2)
        if any(not hasattr(linear, '_infiepflow_packed_linear') for linear in linears):
            return None
        if any(getattr(linear, 'te_quant_params', None) is not None for linear in linears):
            return None
        return cls(experts, cache, linears)

    def __init__(self, experts, cache, linears):
        from megatron.core.fusions.fused_bias_swiglu import weighted_bias_swiglu_impl
        self.experts, self.cache, self.linears = experts, cache, linears
        self.adapters = tuple(linear._infiepflow_packed_linear for linear in linears)
        self.groups = len(self.adapters[0].weights)
        self.activation = weighted_bias_swiglu_impl
        self.original_forwards = []

    def install(self):
        if self.original_forwards:
            raise RuntimeError('Prepared MLP is already installed')
        # Only replace forward bodies. All calls still pass through Module's
        # pre/post hooks, including DDP's parameter-gather synchronization.
        for module, forward in ((self.experts, self),
                                *((linear, _PreparedLinear(linear)) for linear in self.linears)):
            self.original_forwards.append((module, 'forward' in module.__dict__, module.forward))
            module.forward = forward

    def close(self):
        for module, owned, forward in reversed(self.original_forwards):
            if owned:
                module.forward = forward
            else:
                del module.forward
        self.original_forwards.clear()

    def __call__(self, hidden, counts, probabilities):
        check_global_mode()
        splits = self.cache.prepare_splits(counts, self.groups)
        weights = probabilities.unsqueeze(-1)
        fc1, _ = self.linears[0](hidden, splits)
        activated = self.activation(fc1, None, weights, False)
        output, _ = self.linears[1](activated, splits)
        return output, None
