import sys, os, time; sys.path.insert(0,'bench/tools')
exec(open('bench/tools/prof_score.py').read().split('print("tokens"')[0])
import torch
os.environ["BOLTZ_FUSED_DENOISER"]="fp16"
sc = sm.score_model
f = lambda: orig(cap["x"], cap["sigma"], cap["kw"])
t,ref=timeit(f,reps=10,warm=2); print(f"fused fp16 eager-rest: {t*1e3:.1f} ms")
acc={}
for n in ["single_conditioner","atom_attention_encoder","atom_attention_decoder","token_transformer"]:
    mod=getattr(sc,n); fw=mod.forward
    def w(*a,_fw=fw,_n=n,**k):
        torch.mps.synchronize(); t0=time.perf_counter(); r=_fw(*a,**k); torch.mps.synchronize(); acc[_n]=acc.get(_n,0)+time.perf_counter()-t0; return r
    mod.forward=w
timeit(f,reps=5,warm=0); print({k:round(v/5*1e3,2) for k,v in acc.items()})
for n in ["single_conditioner","atom_attention_encoder","atom_attention_decoder","token_transformer"]: del getattr(sc,n).forward
opts={"max_fusion_unique_io_buffers": 24}
for n in ["atom_attention_encoder","atom_attention_decoder","single_conditioner"]:
    mod=getattr(sc,n); mod.forward=torch.compile(mod.forward, dynamic=False, options=opts)
t0=time.perf_counter(); f(); torch.mps.synchronize(); print(f"compile first call {time.perf_counter()-t0:.1f}s")
t,out=timeit(f,reps=10,warm=2); print(f"fused fp16 + compiled enc/dec/cond: {t*1e3:.1f} ms  max|d| vs prev {(out-ref).abs().max().item():.2e}")
