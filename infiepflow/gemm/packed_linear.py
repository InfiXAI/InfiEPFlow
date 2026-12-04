"""BF16 expert linear autograd with prebound weights and FP32 main gradients."""
import torch
from torch.autograd.function import once_differentiable
from transformer_engine.pytorch.module.base import get_dummy_wgrad
from transformer_engine.pytorch.quantization import FP8GlobalStateManager
from transformer_engine.pytorch.cpu_offload import is_cpu_offload_enabled


def check_global_mode():
    if (FP8GlobalStateManager.is_fp8_enabled() or
            FP8GlobalStateManager.is_fp8_calibration() or is_cpu_offload_enabled()):
        raise ValueError('Packed infiepflow linear requires BF16 without CPU offload')


class _GroupedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, adapter, splits, accumulate, *master_weights):
        with torch.autograd.profiler.record_function('infiepflow/packed_grouped_gemm/TN'):
            out = adapter.forward(inp, splits)
        ctx.adapter = adapter
        ctx.splits = splits
        ctx.accumulate = accumulate
        # Save replicas for autograd version checks. Only master
        # parameters get autograd edges and DDP hooks.
        ctx.save_for_backward(inp, *adapter.weights)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        inp = ctx.saved_tensors[0]  # Access unpacks and checks all saved versions.
        adapter = ctx.adapter
        with torch.autograd.profiler.record_function('infiepflow/packed_grouped_gemm/backward'):
            dy = grad_output.contiguous()
            dgrad = adapter.bound.backward_prepared(inp, dy, ctx.splits, ctx.accumulate,
                                                    ctx.needs_input_grad[0], *adapter.backward_weight_ready)
        # GEMM writes main_grad. Dummy parameter gradients run the DDP hooks.
        wgrads = []
        for weight, shape in zip(adapter.master_weights, adapter.grad_shapes):
            if hasattr(weight, 'grad_added_to_main_grad'):
                weight.grad_added_to_main_grad = True
                wgrads.append(get_dummy_wgrad(shape, weight.dtype,
                                             zero=getattr(weight, 'zero_out_wgrad', False)))
            else:
                wgrads.append(None)
        return dgrad, None, None, None, *wgrads


class PackedLinear:
    def __init__(self, cache, module, weights, master_count):
        if (module.apply_bias or not module.fuse_wgrad_accumulation or
                getattr(module, 'tp_size', 1) != 1 or module.sequence_parallel or
                any(w.dtype != torch.bfloat16 or not w.requires_grad for w in weights) or
                getattr(module, 'use_bias', False) or
                any(hasattr(w, '__fsdp_param__') for w in weights) or
                getattr(weights[0], 'overwrite_main_grad', False)):
            raise ValueError('Packed infiepflow linear requires trainable BF16 TP1, no bias/FSDP')
        store = getattr(module, 'wgrad_store', None)
        if store is not None and store.delay_wgrad_compute():
            raise ValueError('Packed infiepflow linear does not support delayed wgrad')
        self.module, self.cache = module, cache
        self.weights = tuple(weights)
        self.master_weights = self.weights[:master_count]
        self.grad_shapes = tuple(list(w.main_grad.shape) for w in self.master_weights)
        self.biases = [getattr(module, f'bias{i}', None) for i in range(len(weights))]
        self.forward_override = None
        self.backward_weight_ready = ()
        self.bound = cache.bind_linear(self.weights, tuple(w.main_grad for w in weights), master_count)

    def forward(self, inp, splits):
        if self.forward_override is not None:
            return self.forward_override(self, inp, splits)
        return self.bound.forward_prepared(inp, splits)

    def __call__(self, inp, splits, is_first_microbatch=None):
        check_global_mode()
        self.check_module_mode()
        if not isinstance(splits, self.cache.bridge.PreparedSplits):
            if any(type(m) is not int for m in splits):
                raise ValueError('Packed linear splits must be CPU integers')
            splits = self.cache.bridge.PreparedSplits(splits, len(self.weights), self.cache.max_expert_tokens)
        return self.prepared(inp, splits, is_first_microbatch)

    def check_module_mode(self):
        if (getattr(self.module, 'fp8', False) or getattr(self.module, 'fp8_calibration', False)
                or self.module.is_debug_iter()):
            raise ValueError('Packed infiepflow linear requires BF16 without calibration or debug quantization')

    def prepared(self, inp, splits, is_first_microbatch=None):
        accumulate = is_first_microbatch is not True
        return _GroupedLinear.apply(inp, self, splits, accumulate, *self.master_weights)
