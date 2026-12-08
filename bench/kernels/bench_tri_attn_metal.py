"""Timing of tri_attention_fused vs boltz's _attention on MPS.

Run:
  env/bin/python bench/kernels/bench_tri_attn_metal.py
  ... --sizes 273 500 --reps 30          (defaults)
  ... --sweep                            (also time the alternative kernel configs)

All variants of one size are timed round-robin (one call each per round, torch.mps.synchronize() around
every call) so that GPU contention from other processes hits them equally; we report median and min
over the rounds. Shapes: B=1, H=4, D=32, I=J=N, inputs laid out exactly like TriangleAttention makes
them (q/k/v are transposed views of [B,I,J,H,D], tri_bias a permuted view, mask_bias [B,I,1,1,J]).

Rows:
  ref_fp32          _attention(q, k, v, [mask_bias, tri_bias]) in fp32 (stock path)
  ref_bf16          same on bf16 tensors (stock path, for context)
  kern_fp32         tri_attention_fused on the strided views (includes the bias prep kernels and output
                    allocation; no .contiguous() copies are needed -- this is the drop-in cost)
  kern_fp32_core    only the attention kernel (biases already prepared)
  kern_fp32_contig  q/k/v .contiguous() copies + kern_fp32 (shows that reading the strided layout
                    directly is better than copying)
  kern_bf16 / kern_bf16_core   as above with bf16 inputs
  *_e2e             + what Attention.forward does next: o.transpose(-2,-3).reshape(B,I,J,H*D)
                    (free for the kernel's default output layout, a copy for the reference)
"""
from __future__ import annotations

import argparse
import math
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tri_attn_metal as M  # noqa: E402

from boltz.model.layers.triangular_attention.primitives import _attention  # noqa: E402

DEV = "mps"
H, D = 4, 32


def make(N, dt, B=1):
    q = torch.randn(B, N, N, H, D, device=DEV).transpose(-2, -3) / math.sqrt(D)
    k = torch.randn(B, N, N, H, D, device=DEV).transpose(-2, -3)
    v = torch.randn(B, N, N, H, D, device=DEV).transpose(-2, -3)
    tri = (2 * torch.randn(B, N, N, H, device=DEV)).permute(0, 3, 1, 2).unsqueeze(-4)
    tok = torch.ones(B, N, device=DEV)
    tok[:, -max(1, N // 20):] = 0
    mask = tok[:, :, None] * tok[:, None, :]
    mb = (1e9 * (mask - 1))[..., :, None, None, :]
    if dt != torch.float32:
        q, k, v, tri, mb = (t.to(dt) for t in (q, k, v, tri, mb))
    return q, k, v, mb, tri


def core_fn(q, k, v, mb, tri, cfg=None):
    """Attention kernel only: bias prep and output allocation done once outside."""
    B, I, Hh, J, Dd = q.shape
    mt, nsg, bk, db = cfg or M.DEFAULT_CFG[q.dtype]
    Jp = (J + bk - 1) // bk * bk
    tbx = tri.expand(B, 1, Hh, J, J)
    tb = M._prep_bias(tbx, B, Hh, J, J, Jp, (tbx.stride(0), tbx.stride(2), tbx.stride(3), tbx.stride(4)), q.device)
    mbx = mb.expand(B, I, 1, 1, J)
    mbp = M._prep_bias(mbx, B, 1, I, J, Jp, (mbx.stride(0), 0, mbx.stride(1), mbx.stride(4)), q.device)
    out = torch.empty((B, I, J, Hh, Dd), device=q.device, dtype=q.dtype).transpose(-2, -3)
    s4 = lambda t: list(t.stride()[:4])
    P = [J, Hh, Jp, I] + s4(q) + s4(k) + s4(v) + s4(out)
    nqb = (J + nsg * 8 - 1) // (nsg * 8)
    fn = getattr(M._lib(), f"tri_attn_{M._DT[q.dtype]}_{mt}_{nsg}_{bk}_{int(db)}")
    return lambda: fn(q, k, v, mbp, tb, out, P, threads=(nqb * nsg * 32, I * Hh, B), group_size=(nsg * 32, 1, 1))


def e2e(f, x):
    def g():
        o = f()
        B, I, Hh, J, Dd = o.shape
        return o.transpose(-2, -3).reshape(B, I, J, Hh * Dd)
    return g


def bench(fns, reps):
    for f in fns.values():  # warm-up (also compiles / allocates)
        f()
        f()
    torch.mps.synchronize()
    res = {k: [] for k in fns}
    for _ in range(reps):
        for name, f in fns.items():
            torch.mps.synchronize()
            t0 = time.perf_counter()
            f()
            torch.mps.synchronize()
            res[name].append((time.perf_counter() - t0) * 1e3)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[273, 500])
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--no-ref-bf16", action="store_true")
    args = ap.parse_args()
    print(f"torch {torch.__version__}; reps={args.reps}; times in ms per call (median / min)")
    for N in args.sizes:
        x32 = make(N, torch.float32)
        x16 = make(N, torch.bfloat16)
        fns = {
            "ref_fp32": lambda: _attention(x32[0], x32[1], x32[2], [x32[3], x32[4]]),
            "kern_fp32": lambda: M.tri_attention_fused(*x32),
            "kern_fp32_core": core_fn(*x32),
            "kern_fp32_contig": lambda: M.tri_attention_fused(*(t.contiguous() for t in x32[:3]), x32[3], x32[4]),
            "kern_bf16": lambda: M.tri_attention_fused(*x16),
            "kern_bf16_core": core_fn(*x16),
        }
        if not args.no_ref_bf16:
            fns["ref_bf16"] = lambda: _attention(x16[0], x16[1], x16[2], [x16[3], x16[4]])
        fns["ref_fp32_e2e"] = e2e(fns["ref_fp32"], x32)
        fns["kern_fp32_e2e"] = e2e(fns["kern_fp32"], x32)
        if args.sweep:
            for dt, x in ((torch.float32, x32), (torch.bfloat16, x16)):
                tn = M._DT[dt]
                for cfg in [(tn, 4, 16, 0), (tn, 4, 16, 1), (tn, 2, 16, 0), (tn, 8, 16, 0), (tn, 4, 8, 0), (tn, 4, 32, 0)] + (
                    [("f32", 4, 16, 0)] if dt != torch.float32 else []
                ):
                    fns[f"core_{tn}_cfg{cfg}"] = core_fn(*x, cfg=cfg)
        res = bench(fns, args.reps)
        ref = statistics.median(res["ref_fp32"])
        print(f"\nN={N} (B=1, I=J={N}, H={H}, D={D})")
        for name, ts in res.items():
            med = statistics.median(ts)
            print(f"  {name:34s} {med:8.3f}  {min(ts):8.3f}   x{ref / med:5.2f} vs ref_fp32")
        del x32, x16, fns
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
