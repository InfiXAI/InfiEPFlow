"""Prepared cuBLASLt algorithms and native bindings for BF16 expert linears."""
import ctypes as C
import os
from pathlib import Path

from ..native import load_extension, prebuilt_path


def initialize_training_cache(config, weight_shapes):
    cache = CachedGroupedGemm(config.max_rank_load)
    try:
        for out_features, in_features in sorted(set(weight_shapes)):
            cache.prepare_linear(out_features, in_features)
    except BaseException:
        cache.close()
        raise
    return cache


class CachedGroupedGemm:
    def __init__(self, max_expert_tokens):
        import torch
        from transformer_engine.pytorch.cpp_extensions.gemm import get_cublas_workspace_size_bytes

        self.device = torch.cuda.current_device()
        self.max_expert_tokens = max_expert_tokens
        self.bridge = load_extension('infiepflow_gemm_bridge')
        self.lib = C.CDLL(str(prebuilt_path('infiepflow_grouped_gemm')))
        self.lib.infiepflow_gemm_error.restype = C.c_char_p
        self.lib.infiepflow_gemm_create.argtypes = [C.c_int, C.c_int, C.c_size_t, C.c_char_p]
        self.lib.infiepflow_gemm_create.restype = C.c_void_p
        self.lib.infiepflow_gemm_prepare.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int]
        self.lib.infiepflow_gemm_prepare_replicas.argtypes = [C.c_void_p, C.c_int]
        self.lib.infiepflow_gemm_destroy.argtypes = [C.c_void_p]
        self.lib.infiepflow_gemm_destroy.restype = None

        cache_dir = Path.home() / '.cache' / 'infiepflow' / 'gemm_tables'
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path = os.fsencode(cache_dir)
        except OSError:
            cache_path = b''
        self.ctx = self.lib.infiepflow_gemm_create(self.device, max_expert_tokens,
                                                   get_cublas_workspace_size_bytes(), cache_path)
        if not self.ctx:
            raise RuntimeError(self.lib.infiepflow_gemm_error().decode())
        self.bindings = []
        self.packed_modules = []
        self.packed_forward = self.original_forward = None

    def prepare_linear(self, out_features, in_features):
        for layout, n, k in ((0, out_features, in_features),
                             (1, in_features, out_features), (2, in_features, out_features)):
            status = self.lib.infiepflow_gemm_prepare(self.ctx, layout, n, k)
            if status < 0:
                raise RuntimeError(self.lib.infiepflow_gemm_error().decode())

    def prepare_overlap(self, replica_count):
        if self.lib.infiepflow_gemm_prepare_replicas(self.ctx, replica_count):
            raise RuntimeError(self.lib.infiepflow_gemm_error().decode())

    def bind_linear(self, weights, grads, master_count):
        bound = self.bridge.BoundLinear(self.ctx, self.device, self.max_expert_tokens,
                                       weights, grads, master_count)
        self.bindings.append(bound)
        return bound

    def prepare_splits(self, counts, groups):
        return self.bridge.prepare_splits(counts, groups, self.max_expert_tokens)

    def install_packed(self, linears, master_count):
        from .packed_linear import PackedLinear
        from transformer_engine.pytorch.module.grouped_linear import GroupedLinear

        if self.packed_forward is not None:
            raise RuntimeError('Packed linear adapter already installed')
        linears = tuple(linears)
        adapters = []
        for linear in linears:
            if hasattr(linear, '_infiepflow_packed_linear'):
                raise RuntimeError('Linear already has a packed adapter')
            weights = tuple(getattr(linear, f'weight{i}') for i in range(2 * master_count))
            adapters.append(PackedLinear(self, linear, weights, master_count))
        original = GroupedLinear.forward

        def forward(linear, inp, m_splits, is_first_microbatch=None):
            adapter = getattr(linear, '_infiepflow_packed_linear', None)
            if adapter is None:
                return original(linear, inp, m_splits, is_first_microbatch)
            out = adapter(inp, m_splits, is_first_microbatch)
            return (out, adapter.biases) if linear.return_bias else out

        for linear, adapter in zip(linears, adapters):
            linear._infiepflow_packed_linear = adapter
        self.packed_modules = list(linears)
        self.original_forward, self.packed_forward = original, forward
        GroupedLinear.forward = forward

    def close(self):
        if self.packed_forward is not None:
            from transformer_engine.pytorch.module.grouped_linear import GroupedLinear

            if GroupedLinear.forward is not self.packed_forward:
                raise RuntimeError('Packed linear adapter replaced by another owner')
            GroupedLinear.forward = self.original_forward
            for linear in self.packed_modules:
                del linear._infiepflow_packed_linear
            self.packed_modules.clear()
            self.packed_forward = self.original_forward = None
        for binding in self.bindings:
            binding.invalidate()
        if self.ctx:
            self.lib.infiepflow_gemm_destroy(self.ctx)
            self.ctx = None
        self.bindings.clear()
