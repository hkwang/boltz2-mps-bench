import sys, os, time; sys.path.insert(0,'bench/tools')
exec(open('bench/tools/prof_score.py').read().split('print("tokens"')[0])
import torch
import boltz.model.layers.fused_diffusion_transformer as fdt
f = lambda: orig(cap["x"], cap["sigma"], cap["kw"])
os.environ["BOLTZ_FUSED_DENOISER"]="off"; t,ref=timeit(f,reps=10,warm=2); print(f"eager: {t*1e3:.1f} ms")
os.environ["BOLTZ_FUSED_DENOISER"]="fp16"
t,o1=timeit(f,reps=10,warm=2); print(f"fused fp16: {t*1e3:.1f} ms  max|d| {(o1-ref).abs().max().item():.2e}")
fdt._cache.clear(); os.environ["BOLTZ_FUSED_DENOISER_COMPILE"]="1"
t0=time.perf_counter(); f(); torch.mps.synchronize(); print(f"compile {time.perf_counter()-t0:.1f}s")
t,o2=timeit(f,reps=10,warm=2); print(f"fused fp16 compiled: {t*1e3:.1f} ms  max|d| vs eager {(o2-ref).abs().max().item():.2e} vs fused {(o2-o1).abs().max().item():.2e}")
