import sys, time, torch
from pathlib import Path
from boltz.model.models.boltz2 import Boltz2
N=int(sys.argv[1]) if len(sys.argv)>1 else 273
dev=torch.device("mps"); torch.manual_seed(0)
m=Boltz2.load_from_checkpoint(Path.home()/".boltz/boltz2_conf.ckpt",strict=False,map_location="cpu",weights_only=False).eval()
L=m.pairformer_module.layers[0].to(dev)
z=torch.randn(1,N,N,128,device=dev); pm=torch.ones(1,N,N,device=dev)
pm[:, :, N-5:]=0; pm[:, N-5:, :]=0  # some padding to exercise mask
chunk=512 if N<=384 else 128
def t(fn,reps=10):
    with torch.no_grad():
        for _ in range(2): fn()
        torch.mps.synchronize(); t0=time.perf_counter()
        for _ in range(reps): out=fn()
        torch.mps.synchronize()
    return (time.perf_counter()-t0)/reps*1e3, out
for name in ["tri_att_start","tri_att_end"]:
    mod=getattr(L,name)
    tb,ob=t(lambda: mod(z,mask=pm,chunk_size=chunk))
    ts,os_=t(lambda: mod(z,mask=pm,chunk_size=chunk,use_flash_attn=True))
    d=(ob-os_).abs()
    print(f"{name}: stock {tb:.2f} ms | sdpa {ts:.2f} ms | max|diff| {d.max().item():.2e} mean {d.mean().item():.2e} | ref scale {ob.abs().mean().item():.2e}")
