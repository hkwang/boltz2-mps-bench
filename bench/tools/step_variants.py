"""Pipelined score-call time and deviation vs eager fp32 for fused variants."""
import sys, os, time; sys.path.insert(0, 'bench/tools')
exec(open('bench/tools/prof_score.py').read().split('print("tokens"')[0])
import torch
import boltz.model.layers.fused_diffusion_transformer as fdt
f = lambda: orig(cap["x"], cap["sigma"], cap["kw"])
def pipe(reps=30):
    with torch.no_grad():
        for _ in range(3): o = f()
        torch.mps.synchronize(); t = time.perf_counter()
        for _ in range(reps): f()
        torch.mps.synchronize(); return (time.perf_counter() - t) / reps * 1e3, o
os.environ["BOLTZ_FUSED_DENOISER"] = "off"; t, ref = pipe(); print(f"{sys.argv[1]} eager fp32: {t:.2f} ms")
for dt, kern, gemm in (("fp32", "0", "0"), ("fp32", "1", "0"), ("fp16", "0", "0"), ("fp16", "1", "0"), ("fp16", "1", "1")):
    fdt._cache.clear(); fdt._GEMM_OK = None
    os.environ.update(BOLTZ_FUSED_DENOISER=dt, BOLTZ_MPS_TOKEN_ATTN_KERNEL=kern, BOLTZ_MPS_TENSOR_GEMM=gemm)
    t, o = pipe()
    print(f"  {dt} attn_kernel={kern} tensor_gemm={gemm}: {t:.2f} ms  max|d| {(o-ref).abs().max().item():.2e}")
