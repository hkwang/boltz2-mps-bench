import sys, time, torch, os
from pathlib import Path
from boltz.model.models.boltz2 import Boltz2
from boltz.model.layers.initialize import skip_trunc_normal_init
import torch._inductor.config as icfg; icfg.max_fusion_unique_io_buffers = 24
N=int(sys.argv[1]); dt={"bf16":torch.bfloat16,"fp16":torch.float16,"fp32":None}[sys.argv[2]]; dyn=sys.argv[3]=="dyn"
dev="mps"; torch.manual_seed(0)
with skip_trunc_normal_init():
    m=Boltz2.load_from_checkpoint(Path.home()/".boltz/boltz2_conf.ckpt",strict=False,map_location="cpu",weights_only=False).eval()
L=m.pairformer_module.layers[0].to(dev)
s=torch.randn(1,N,384,device=dev); z=torch.randn(1,N,N,128,device=dev); mk=torch.ones(1,N,device=dev); pm=torch.ones(1,N,N,device=dev)
ch = 512 if N<=384 else 128
def run(layer):
    ctx = torch.autocast("mps",dtype=dt) if dt else torch.autocast("mps",enabled=False)
    with torch.no_grad(), ctx: return layer(s,z,mk,pm,chunk_size_tri_attn=ch)
def tm(fn,r=5):
    fn(); torch.mps.synchronize(); t=time.perf_counter()
    for _ in range(r): o=fn()
    torch.mps.synchronize(); return (time.perf_counter()-t)/r*1e3, o
te,(se,ze)=tm(lambda: run(L))
cl=torch.compile(L, dynamic=dyn)
t0=time.perf_counter(); run(cl); torch.mps.synchronize(); ct=time.perf_counter()-t0
tc,(sc,zc)=tm(lambda: run(cl))
with torch.no_grad(), torch.autocast("mps", enabled=False):
    s32, z32 = L(s, z, mk, pm, chunk_size_tri_attn=ch)
rel = lambda a: ((a.float()-z32).abs().max().item(), ((a.float()-z32).norm()/z32.norm()).item())
print("vs fp32 eager: eager", rel(ze), "compiled", rel(zc), "| s:", ((se.float()-s32).abs().max().item(), (sc.float()-s32).abs().max().item()))
print(f"N={N} {sys.argv[2]} dyn={dyn}: eager {te:.1f} ms | compiled {tc:.1f} ms | compile {ct:.1f}s | max|dz| {(ze.float()-zc.float()).abs().max().item():.2e} (|z|~{ze.float().abs().mean().item():.2f})")
