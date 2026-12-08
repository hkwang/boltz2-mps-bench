import sys, os, time; sys.path.insert(0,'bench/tools')
os.environ.update(BOLTZ_MPS_COMPILE="1")
from devharness import load
import torch
H=load(sys.argv[1]); m=H.m
msa=m.msa_module; L0=msa.layers[0]
print("msa children", [n for n,_ in msa.named_children()], "layer children", [n for n,_ in L0.named_children()])
acc={}
def wrap(obj, name, label):
    f=getattr(obj,name)
    def w(*a,**k):
        torch.mps.synchronize(); t=time.perf_counter(); r=f(*a,**k); torch.mps.synchronize(); acc[label]=acc.get(label,0)+time.perf_counter()-t; return r
    setattr(obj,name,w)
for i,L in enumerate(msa.layers):
    for n in ["pair_weighted_averaging","msa_transition","outer_product_mean","pairformer_layer"]:
        wrap(getattr(L,n),"forward",n)
wrap(msa,"forward","msa_module_total")
with torch.no_grad(), torch.autocast("mps",dtype=torch.bfloat16):
    for rep in range(2):
        acc.clear(); m(H.batch, recycling_steps=0, num_sampling_steps=2, diffusion_samples=1, run_confidence_sequentially=True)
print("msa depth feats:", H.batch["msa"].shape, {k:round(v*1e3,1) for k,v in acc.items()})
