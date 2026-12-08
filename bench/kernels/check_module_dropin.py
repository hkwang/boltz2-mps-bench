"""End-to-end drop-in check: boltz TriangleAttention (starting + ending node) with primitives._attention
monkey-patched to tri_attn_metal.attention, vs. the stock module. No boltz files are modified.

  env/bin/python bench/kernels/check_module_dropin.py [N]
"""
import os, statistics, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tri_attn_metal as M
import boltz.model.layers.triangular_attention.primitives as prim
from boltz.model.layers.triangular_attention.attention import TriangleAttention

N = int(sys.argv[1]) if len(sys.argv) > 1 else 273
torch.manual_seed(0)
dev = "mps"
c_z = 128
x = torch.randn(1, N, N, c_z, device=dev)
tok = torch.ones(1, N, device=dev); tok[:, -N // 15:] = 0
mask = tok[:, :, None] * tok[:, None, :]
stock = prim._attention
for starting in (True, False):
    mod = TriangleAttention(c_z, 32, 4, starting=starting).to(dev).eval()
    with torch.no_grad():
        for p in mod.parameters():  # non-trivial weights (default init zeroes some layers)
            p.copy_(torch.randn_like(p) * (1.0 / p.shape[-1] ** 0.5))
        prim._attention = stock
        ref = mod(x, mask=mask)
        prim._attention = M.attention
        out = mod(x, mask=mask)
        err = (out - ref).abs().max().item()
        ts = {"stock": [], "fused": []}
        for _ in range(10):
            for name, fn in (("stock", stock), ("fused", M.attention)):
                prim._attention = fn
                torch.mps.synchronize(); t0 = time.perf_counter(); mod(x, mask=mask); torch.mps.synchronize()
                ts[name].append((time.perf_counter() - t0) * 1e3)
        prim._attention = stock
    print(f"TriangleAttention(starting={starting}) N={N}: max|out-ref|={err:.2e} (max|ref|={ref.abs().max().item():.2f}); "
          f"module ms stock {statistics.median(ts['stock']):.2f}  fused {statistics.median(ts['fused']):.2f}")
