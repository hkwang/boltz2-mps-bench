import sys, time, torch
from pathlib import Path
from boltz.model.models.boltz2 import Boltz2
N=int(sys.argv[1]) if len(sys.argv)>1 else 273
dev=torch.device("mps"); torch.manual_seed(0)
m=Boltz2.load_from_checkpoint(Path.home()/".boltz/boltz2_conf.ckpt",strict=False,map_location="cpu",weights_only=False).eval()
L=m.pairformer_module.layers[0].to(dev)
s=torch.randn(1,N,384,device=dev); z=torch.randn(1,N,N,128,device=dev); mk=torch.ones(1,N,device=dev); pm=torch.ones(1,N,N,device=dev)
def t(fn,reps=10):
    with torch.no_grad():
        t0=time.perf_counter(); fn(); torch.mps.synchronize(); first=time.perf_counter()-t0
        for _ in range(2): fn()
        torch.mps.synchronize(); t0=time.perf_counter()
        for _ in range(reps): out=fn()
        torch.mps.synchronize()
    return (time.perf_counter()-t0)/reps*1e3, first, out
for name, fn_ref in [("tri_att_start", lambda mod: mod(z,mask=pm,chunk_size=512)), ("tri_mul_out", lambda mod: mod(z,mask=pm)), ("transition_z", lambda mod: mod(z))]:
    mod=getattr(L,name)
    tb,_,ob=t(lambda: fn_ref(mod))
    try:
        cm=torch.compile(mod)
        tc,first,oc=t(lambda: fn_ref(cm))
        print(f"{name}: eager {tb:.2f} ms | compiled {tc:.2f} ms (first call {first:.1f}s) | max|diff| {(ob-oc).abs().max().item():.2e}", flush=True)
    except Exception as e:
        print(name, "compile failed:", type(e).__name__, str(e)[:300], flush=True)
