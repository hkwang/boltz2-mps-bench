"""fp32 trunk: per-block pairformer timing (synced, uncompiled) and total trunk time with/without compile.

usage: prof_trunk32.py <target> [compile 0|1]
"""
import sys, os, time; sys.path.insert(0, 'bench/tools')
os.environ["BOLTZ_MPS_COMPILE"] = sys.argv[2] if len(sys.argv) > 2 else "0"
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
def run(per_block):
    acc.clear()
    with torch.no_grad():
        torch.mps.synchronize(); t = time.perf_counter()
        m(H.batch, recycling_steps=3, num_sampling_steps=2, diffusion_samples=1, run_confidence_sequentially=True)
        torch.mps.synchronize(); return time.perf_counter() - t
print("total (2 sampling steps incl.):", [f"{run(False)*1e3:.0f}ms" for _ in range(3)], flush=True)
if os.environ["BOLTZ_MPS_COMPILE"] == "0":
    wrap(m.msa_module, "msa_module"); wrap(m.pairformer_module, "pairformer_total")
    names = ["attention", "tri_mul_out", "tri_mul_in", "tri_att_start", "tri_att_end", "transition_s", "transition_z"]
    for L in m.pairformer_module.layers:
        for n in names:
            if hasattr(L, n): wrap(getattr(L, n), n)
    for rep in range(2):
        tot = run(True)
    print(f"synced total {tot*1e3:.0f}ms")
    for k, v in sorted(acc.items(), key=lambda kv: -sum(kv[1])):
        print(f"  {k:18s} {sum(v)*1e3:8.0f} ms  over {len(v)} calls  ({sum(v)/len(v)*1e3:.2f} ms/call)")
