"""Time the sub-ops of one real Boltz-2 PairformerLayer on MPS at a given token count."""
import sys
import time
from pathlib import Path

import torch

from boltz.main import Boltz2DiffusionParams, PairformerArgsV2, MSAModuleArgs  # noqa: F401
from boltz.model.models.boltz2 import Boltz2

N = int(sys.argv[1]) if len(sys.argv) > 1 else 273
REPS = 10
dev = torch.device("mps")
torch.manual_seed(0)

ckpt = Path.home() / ".boltz/boltz2_conf.ckpt"
model = Boltz2.load_from_checkpoint(ckpt, strict=False, map_location="cpu", weights_only=False)
model.eval()
pf = model.pairformer_module.to(dev)
layer = pf.layers[0]
print(type(layer).__name__, [n for n, _ in layer.named_children()])

s = torch.randn(1, N, 384, device=dev)
z = torch.randn(1, N, N, 128, device=dev)
mask = torch.ones(1, N, device=dev)
pair_mask = torch.ones(1, N, N, device=dev)


AUTODT = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(sys.argv[2] if len(sys.argv) > 2 else "", None)


def t(name, fn):
    import contextlib
    ac = torch.autocast("mps", dtype=AUTODT) if AUTODT else contextlib.nullcontext()
    with torch.no_grad(), ac:
        for _ in range(2):
            fn()
        torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(REPS):
            fn()
        torch.mps.synchronize()
    dt = (time.perf_counter() - t0) / REPS * 1e3
    print(f"{name:28s} {dt:8.2f} ms")
    return dt


chunk = 512 if N <= 384 else 128  # mirrors const.chunk_size_threshold
tot = 0
tot += t("tri_mul_out", lambda: layer.tri_mul_out(z, mask=pair_mask))
tot += t("tri_mul_in", lambda: layer.tri_mul_in(z, mask=pair_mask))
tot += t("tri_att_start", lambda: layer.tri_att_start(z, mask=pair_mask, chunk_size=chunk))
tot += t("tri_att_end", lambda: layer.tri_att_end(z, mask=pair_mask, chunk_size=chunk))
tot += t("transition_z", lambda: layer.transition_z(z))
tot += t("attention(s)", lambda: layer.attention(s=layer.pre_norm_s(s), z=z, mask=mask, k_in=layer.pre_norm_s(s)))
tot += t("transition_s", lambda: layer.transition_s(s))
print(f"{'sum':28s} {tot:8.2f} ms")
t("full layer", lambda: layer(s, z, mask, pair_mask))
