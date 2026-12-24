"""Global operation counting without module hooks or execution decomposition."""

from __future__ import annotations

from collections import defaultdict

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.flop_counter import flop_registry, sdpa_flop, sdpa_backward_flop


class LightweightFlopCounter(TorchDispatchMode):
    """Count the native execution, retaining only operation names and integers.

    Use PyTorch's existing FLOP formulas (multiply-add = two FLOPs), but do not
    install ModuleTracker's autograd hooks or request operator decompositions.
    In particular, checkpointed activations must not be retained by accounting.
    As with FlopCounterMode, scalar/softmax/normalization work is excluded.
    Custom Triton work is counted separately by ``count_csr_flops``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.counts: dict[str, int] = defaultdict(int)
        self.registry = dict(flop_registry)
        # The stock registry omits CPU FlashAttention. Count it directly using
        # the CUDA attention formulas, without forcing another attention kernel.
        for name, formula in (
            ("_scaled_dot_product_flash_attention_for_cpu", sdpa_flop),
            ("_scaled_dot_product_flash_attention_for_cpu_backward", sdpa_backward_flop),
        ):
            packet = getattr(torch.ops.aten, name, None)
            if packet is not None:
                self.registry[packet] = formula

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        output = func(*args, **kwargs)
        packet = func._overloadpacket
        formula = self.registry.get(packet)
        if formula is not None:
            self.counts[str(packet)] += int(formula(*args, **kwargs, out_val=output))
        return output

    def get_total_flops(self) -> int:
        return sum(self.counts.values())
