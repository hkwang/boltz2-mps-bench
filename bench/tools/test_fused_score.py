import sys, os; sys.path.insert(0,'bench/tools')
exec(open('bench/tools/prof_score.py').read().split('print("tokens"')[0])
import torch
f = lambda: orig(cap["x"], cap["sigma"], cap["kw"])
os.environ["BOLTZ_FUSED_DENOISER"]="off"; t0,ref=timeit(f,reps=10,warm=2)
print(f"eager fp32: {t0*1e3:.1f} ms")
for mode in ["fp32","fp16","bf16","off"]:
    os.environ["BOLTZ_FUSED_DENOISER"]=mode
    t,out=timeit(f,reps=10,warm=2); d=(out-ref).abs()
    print(f"fused {mode:5s}: {t*1e3:.1f} ms  max|d| {d.max().item():.2e}  mean|d| {d.mean().item():.2e}")
