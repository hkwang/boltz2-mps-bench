"""Score-call time and deviation: eager vs fused (with/without the token attention kernel)."""
import sys, os, time; sys.path.insert(0, 'bench/tools')
exec(open('bench/tools/prof_score.py').read().split('print("tokens"')[0])
import torch
import boltz.model.layers.fused_diffusion_transformer as fdt
f = lambda: orig(cap["x"], cap["sigma"], cap["kw"])
os.environ["BOLTZ_FUSED_DENOISER"] = "off"; t, ref = timeit(f, reps=20, warm=3); print(f"{sys.argv[1]} eager fp32: {t*1e3:.2f} ms")
for dt in ("fp32", "fp16"):
    for kern in ("0", "1"):
        fdt._cache.clear(); os.environ["BOLTZ_FUSED_DENOISER"] = dt; os.environ["BOLTZ_MPS_TOKEN_ATTN_KERNEL"] = kern
        t, o = timeit(f, reps=20, warm=3)
        print(f"  fused {dt} kernel={kern}: {t*1e3:.2f} ms  max|d| vs eager {(o-ref).abs().max().item():.2e}")
