import sys, time, os; sys.path.insert(0,'bench/tools')
exec(open('bench/tools/prof_score.py').read().split('print("tokens"')[0])
import torch
dtype = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}[sys.argv[2] if len(sys.argv)>2 else "fp32"]
sc = sm.score_model
t0=time.perf_counter()
import torch._inductor.config as icfg; icfg.max_fusion_unique_io_buffers = int(os.environ.get("MAXIO","24"))
csc = torch.compile(sc, dynamic=False)
sm.score_model = csc
def f():
    if dtype is None: return orig(cap["x"], cap["sigma"], cap["kw"])
    with torch.autocast('mps', dtype=dtype): return orig(cap["x"], cap["sigma"], cap["kw"])
with torch.no_grad():
    out=f(); torch.mps.synchronize()
print(f"first call (compile) {time.perf_counter()-t0:.1f}s", flush=True)
with torch.no_grad():
    t0=time.perf_counter(); f(); torch.mps.synchronize(); print(f"2nd call {1e3*(time.perf_counter()-t0):.1f} ms")
t,o=timeit(f,reps=10,warm=1); print(f"compiled {sys.argv[2] if len(sys.argv)>2 else 'fp32'}: {t*1e3:.1f} ms/call")
sm.score_model = sc
t,ref=timeit(lambda: orig(cap["x"], cap["sigma"], cap["kw"]),reps=3,warm=1)
print("max|d| vs eager fp32:", (o.float()-ref).abs().max().item())
