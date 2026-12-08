import sys, time, torch
from pathlib import Path
from boltz.model.models.boltz2 import Boltz2
from boltz.model.layers.pairformer import PairformerLayer
from boltz.model.layers.initialize import skip_trunc_normal_init
import torch._inductor.config as icfg; icfg.max_fusion_unique_io_buffers = 24
import torch._dynamo.utils as du
N=int(sys.argv[1]); dev="mps"
with skip_trunc_normal_init():
    m=Boltz2.load_from_checkpoint(Path.home()/".boltz/boltz2_conf.ckpt",strict=False,map_location="cpu",weights_only=False).eval()
pf=m.pairformer_module.to(dev)
s=torch.randn(1,N,384,device=dev); z=torch.randn(1,N,N,128,device=dev)*0.5; mk=torch.ones(1,N,device=dev); pm=torch.ones(1,N,N,device=dev)
ch = 512 if N<=384 else 128
cf = torch.compile(PairformerLayer.forward, dynamic=False)
def call(i):
    with torch.no_grad(), torch.autocast("mps",dtype=torch.bfloat16):
        return cf(pf.layers[i], s, z, mk, pm, ch)
for i in range(4):
    t=time.perf_counter(); call(i); torch.mps.synchronize(); print(f"layer {i} first call {time.perf_counter()-t:.2f}s", flush=True)
t=time.perf_counter()
for i in range(len(pf.layers)): call(i)
torch.mps.synchronize(); print(f"all {len(pf.layers)} layers (warm): {(time.perf_counter()-t)*1e3/len(pf.layers):.1f} ms/layer")
print("dynamo counters:", {k: dict(v) for k,v in du.counters.items() if k in ('stats','frames','recompiles')})
