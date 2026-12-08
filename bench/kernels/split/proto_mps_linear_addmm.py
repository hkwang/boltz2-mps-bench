"""Faster biased ``nn.Linear`` on MPS.

On MPS, ``F.linear(x, w, b)`` with a bias runs noticeably slower than
``torch.addmm(b, x2d, w.t())`` for the small and medium shapes Boltz uses
(e.g. 124x768 @ 768x3072 fp16: 43 -> 25 us; 992x128 @ 128x128 fp32:
26 -> 18 us), and the two return bitwise identical results (checked for
fp32/fp16/bf16, contiguous and strided inputs). For fp32 with very many rows
(> 32768) addmm becomes slower, so those keep ``F.linear``.

``install(model)`` overrides ``forward`` on every biased ``nn.Linear``
instance; ``BOLTZ_MPS_ADDMM=0`` disables it.
"""

import os
import types

import torch
import torch.nn.functional as F
from torch import Tensor, nn

ENV_VAR = "BOLTZ_MPS_ADDMM"
FP32_MAX_ROWS = 32768


def enabled() -> bool:
    return os.environ.get(ENV_VAR, "1").strip().lower() not in ("0", "off", "false")


def linear(x: Tensor, weight: Tensor, bias=None) -> Tensor:  # noqa: ANN001
    """``F.linear(x, weight, bias)``, via addmm where that is faster on MPS."""
    if (
        bias is not None
        and x.device.type == "mps"
        and x.dim() >= 2
        and x.dtype == weight.dtype == bias.dtype
        and not torch.is_autocast_enabled("mps")
    ):
        k = x.shape[-1]
        rows = x.numel() // k if k else 0
        if rows and (x.dtype != torch.float32 or rows <= FP32_MAX_ROWS):
            out = torch.addmm(bias, x.reshape(rows, k), weight.t())
            return out.view(*x.shape[:-1], weight.shape[0])
    return F.linear(x, weight, bias)


def _forward(self: nn.Linear, x: Tensor) -> Tensor:
    return linear(x, self.weight, self.bias)


def install(model: nn.Module) -> int:
    """Route biased nn.Linear modules of ``model`` through :func:`linear`. Idempotent."""
    if not enabled():
        return 0
    n = 0
    for m in model.modules():
        if type(m) is nn.Linear and m.bias is not None and "forward" not in m.__dict__:
            m.forward = types.MethodType(_forward, m)
            n += 1
    return n
