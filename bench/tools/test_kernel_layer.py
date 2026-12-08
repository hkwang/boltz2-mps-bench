import sys, time, torch, os
from pathlib import Path
from boltz.model.models.boltz2 import Boltz2
from boltz.model.layers.pairformer import PairformerLayer
from boltz.model.layers.initialize import skip_trunc_normal_init
N=int(sys.argv[1]); dev="mps"; torch.manual_seed(0)
with skip_trunc_normal_init():
    m=Boltz2.load_from_checkpoint(Path.home()/".boltz/boltz2_conf.ckpt",strict=False,map_location="cpu",weights_only=False).eval()
pf=m.pairformer_module.to(dev); L=pf.layers[0]
s=torch.randn(1,N,384,device=dev); z=torch.randn(1,N,N,128,device=dev)*0.5; mk=torch.ones(1,N,device=dev); mk[:, -3:]=0; pm=mk[:,:,None]*mk[:,None,:]
ch = 512 if N<=384 else 128
cf = torch.compile(PairformerLayer.forward, dynamic=False, options={"max_fusion_unique_io_buffers": 24})
def run(fn, dt):
    ctx = torch.autocast("mps",dtype=dt) if dt else torch.autocast("mps",enabled=False)
    with torch.no_grad(), ctx: return fn(L, s, z, mk, pm, ch)
def tm(fn, dt, r=5):
    run(fn,dt); torch.mps.synchronize(); t=time.perf_counter()
    for _ in range(r): o=run(fn,dt)
    torch.mps.synchronize(); return (time.perf_counter()-t)/r*1e3, o
res={}
for kern in ["0","1"]:
    os.environ["BOLTZ_MPS_TRIATTN_KERNEL"]=kern
    torch._dynamo.reset()
    for name,fn,dt in [("eager fp32",PairformerLayer.forward,None),("eager bf16",PairformerLayer.forward,torch.bfloat16),("compiled bf16",cf,torch.bfloat16)]:
        t,(so,zo)=tm(fn,dt); res[(kern,name)]=zo.float()
        print(f"kernel={kern} {name:14s} {t:6.1f} ms", flush=True)
ref=res[("0","eager fp32")]; real=pm[0].bool()
for k,v in res.items():
    d=(v-ref)[0][real]; print(k, f"max|dz| vs stock fp32 (real tokens): {d.abs().max().item():.2e}")
