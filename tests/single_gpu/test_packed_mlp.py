"""Compare PackedMLP with Transformer Engine on one GPU."""
from contextlib import ExitStack
from types import SimpleNamespace

import torch

from infiepflow.gemm.cached_gemm import CachedGroupedGemm
from infiepflow.gemm.mlp import PackedMLP
from infiepflow.storage.arena import ReplicaArena


class Experts(torch.nn.Module):
    def __init__(self, fc1, fc2):
        super().__init__()
        self.linear_fc1, self.linear_fc2 = fc1, fc2
        self.num_local_experts = 2
        self.config = SimpleNamespace(activation_func=torch.nn.functional.silu,
                                      gated_linear_unit=True, bias_activation_fusion=True)


def linear_weights(linear, groups):
    return [getattr(linear, f'weight{index}') for index in range(groups)]


def grouped_linears(groups, device):
    from transformer_engine.pytorch import GroupedLinear

    linears = [GroupedLinear(groups, 128, width, bias=False, params_dtype=torch.bfloat16,
                             device=device, fuse_wgrad_accumulation=True) for width in (256, 128)]
    for linear in linears:
        linear.disable_parameter_transpose_cache = False
        for weight in linear_weights(linear, groups):
            weight.main_grad = torch.zeros_like(weight, dtype=torch.float32)
            weight.grad_added_to_main_grad = False
            weight.zero_out_wgrad = True
    return linears


def check_packed_mlp(device):
    from megatron.core.fusions.fused_bias_swiglu import weighted_bias_swiglu_impl

    torch.manual_seed(917)
    linears, reference = grouped_linears(2, device), grouped_linears(4, device)
    experts = Experts(*linears)
    arena = ReplicaArena(2, (256, 128), (128, 128), torch.bfloat16, device)
    arena.bind(experts)
    weights = [linear_weights(linear, 4) for linear in linears]
    reference_weights = [linear_weights(linear, 4) for linear in reference]
    with torch.no_grad():
        arena.weights.normal_(std=0.02)
        for group, expected_group in zip(weights, reference_weights):
            for weight, expected_weight in zip(group, expected_group):
                expected_weight.copy_(weight)

    with ExitStack() as resources:
        cache = CachedGroupedGemm(512)
        resources.callback(cache.close)
        for shape in arena.shapes:
            cache.prepare_linear(*shape)
        cache.install_packed(linears, 2)
        packed = PackedMLP.create(experts, cache)
        assert packed is not None
        resources.callback(packed.close)
        packed.install()

        for microbatch, splits in enumerate(([1, 0, 31, 9], [7, 11, 0, 2])):
            first = microbatch == 0
            for linear in linears:
                linear.is_first_microbatch = first
            # Master gradients accumulate across microbatches. Each replica gradient is overwritten.
            arena.grads.fill_(19)
            for group in reference_weights:
                for weight in group[arena.slots:]:
                    weight.main_grad.zero_()
            x = torch.randn(sum(splits), 128, device=device, dtype=torch.bfloat16) * 0.02
            p = torch.rand(sum(splits), device=device)
            p[::3] = 0
            dy = torch.randn_like(x) * 0.02

            x_ref, p_ref = x.clone().requires_grad_(), p.clone().requires_grad_()
            hidden = reference[0](x_ref, splits, is_first_microbatch=first)
            hidden = weighted_bias_swiglu_impl(hidden, None, p_ref.unsqueeze(-1))
            expected = reference[1](hidden, splits, is_first_microbatch=first)
            expected.backward(dy)

            x.requires_grad_()
            p.requires_grad_()
            with arena.operands(experts):
                actual, _ = experts(x, torch.tensor(splits), p)
            actual.backward(dy)

            comparisons = [('output', actual, expected), ('input_grad', x.grad, x_ref.grad),
                           ('router_grad', p.grad, p_ref.grad)]
            for component, (group, expected_group) in enumerate(zip(weights, reference_weights), 1):
                for index, (weight, expected_weight) in enumerate(zip(group, expected_group)):
                    comparisons.append((f'fc{component}_wgrad_{index}', weight.main_grad, expected_weight.main_grad))
            for name, actual_tensor, expected_tensor in comparisons:
                torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0, msg=f'{name}: {splits}')
            print(f'PackedMLP matched Transformer Engine for expert splits {splits}', flush=True)


if __name__ == '__main__':
    check_packed_mlp(torch.device('cuda', torch.cuda.current_device()))
