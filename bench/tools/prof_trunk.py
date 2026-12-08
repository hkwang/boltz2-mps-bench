"""Warm per-module timing of the trunk (msa module, pairformer) under the fast config."""
import sys, os, time; sys.path.insert(0, 'bench/tools')
os.environ.setdefault("BOLTZ_MPS_COMPILE", "1")
from devharness import load
import torch
H = load(sys.argv[1]); m = H.m
acc = {}
def wrap(obj, label):
    f = obj.forward
    def w(*a, **k):
        torch.mps.synchronize(); t = time.perf_counter(); r = f(*a, **k); torch.mps.synchronize()
        acc.setdefault(label, []).append(time.perf_counter() - t); return r
    obj.forward = w
wrap(m.msa_module, "msa"); wrap(m.pairformer_module, "pairformer")
for L in m.msa_module.layers:
    for n in ["pair_weighted_averaging", "msa_transition", "outer_product_mean"]:
        wrap(getattr(L, n), n)
with torch.no_grad(), torch.autocast("mps", dtype=torch.bfloat16):
    for rep in range(3):
        acc.clear(); torch.mps.synchronize(); t = time.perf_counter()
        m(H.batch, recycling_steps=3, num_sampling_steps=2, diffusion_samples=1, run_confidence_sequentially=True)
        torch.mps.synchronize(); tot = time.perf_counter() - t
        print(rep, f"total {tot*1e3:.0f}ms", {k: f"{sum(v)*1e3:.0f}ms/{len(v)}" for k, v in acc.items()}, flush=True)
