"""Cold allocation of NCCL-registerable BF16 weight buffers."""
import functools

import torch


@functools.lru_cache(maxsize=1)
def allocator_extension():
    from ..native import load_extension
    return load_extension('infiepflow_storage')


def allocate_parameter_buffer(numel, *, dtype, device, requires_grad=False):
    if dtype != torch.bfloat16 or requires_grad:
        raise ValueError('infiepflow registered parameter buffers require BF16 without grad')
    index = device if isinstance(device, int) else torch.device(device).index
    if index is None:
        index = torch.cuda.current_device()
    return allocator_extension().allocate(numel, index)
