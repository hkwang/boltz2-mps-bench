"""Ablate pieces of the Metal token-transformer loop (pipelined timing) to attribute GPU time."""
import sys, os, time; sys.path.insert(0, 'bench/tools')
os.environ["BOLTZ_FUSED_DENOISER"] = "fp16"
exec(open('bench/tools/pipe_parts.py').read().split('print(sys.argv[1]')[0])
import torch.nn.functional as F
import boltz.model.layers.mps_rowwise as R
import boltz.model.layers.triangular_attention.mps_kernel as K
a, k = caps["token_transformer"]
run = lambda: origs["token_transformer"](*a, **k)
print(sys.argv[1], "token transformer", f"{pipe(run):.2f} ms")
saved = dict(ta=K.token_attention, sw=R.swiglu, rl=R.resid_ln_mod, lin=F.linear)
K.token_attention = lambda q, k_, v, g, mb, tb, **kw: q
print("  - attention kernel", f"{pipe(run):.2f}"); K.token_attention = saved["ta"]
R.swiglu = lambda h: h[..., : h.shape[-1] // 3]
print("  - swiglu", f"{pipe(run):.2f}"); R.swiglu = saved["sw"]
R.resid_ln_mod = lambda a_, g, y, sh, sc, eps: y
print("  - resid_ln_mod", f"{pipe(run):.2f}"); R.resid_ln_mod = saved["rl"]
cache = {}
def fake_lin(x, w, b=None):
    key = (x.shape, w.shape[0])
    if key not in cache: cache[key] = torch.zeros(*x.shape[:-1], w.shape[0], device=x.device, dtype=x.dtype)
    return cache[key]
F.linear = fake_lin
print("  - all linears", f"{pipe(run):.2f}"); F.linear = saved["lin"]
