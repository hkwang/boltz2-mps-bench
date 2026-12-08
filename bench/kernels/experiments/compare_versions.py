"""Round-robin timing of the kernel versions tried during development (N=273 by default).

  env/bin/python bench/kernels/experiments/compare_versions.py [N]

v1  tri_attn_v1.py        first version: generic-stride scalar loads, BK=32, K transposed by simdgroup_load
v2  variants 'ta'         + 16-byte vector loads, padded bias copies with 8-byte loads, K stored transposed
v3  variants 'td'         no threadgroup memory: each simdgroup builds K/V fragments from device memory
v4  variants 'tp'         v2 + register prefetch of the next K/V/bias block (+ optional double buffer)
mpp tri_attn_mpp.metal    Metal 4 MetalPerformancePrimitives matmul2d (cooperative tensors) per simdgroup
final ../tri_attn_metal.py  v4 + fp32 log2e-prescaled biases from a prep kernel, idle-simdgroup / tail-tile skipping
"""
import math, os, statistics, sys, time
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import tri_attn_v1 as V1
import tri_attn_variants as VV
import tri_attn_metal as FIN
from boltz.model.layers.triangular_attention.primitives import _attention

N = int(sys.argv[1]) if len(sys.argv) > 1 else 273
B, H, D = 1, 4, 32
dev = "mps"
mpp_lib = torch.mps.compile_shader(open(os.path.join(HERE, "tri_attn_mpp.metal")).read())

def mpp_run(name, nsg, bqs, bk, q, k, v, mask_bias, tri_bias):
    B, I, H, J, D = q.shape; dt = q.dtype
    Jp = (J + bk - 1) // bk * bk
    tb = torch.zeros((B, H, J, Jp), device=q.device, dtype=dt); tb[..., :J] = tri_bias.expand(B, 1, H, J, J)[:, 0]
    mb = torch.zeros((B, I, Jp), device=q.device, dtype=dt); mb[..., :J] = mask_bias.expand(B, I, 1, 1, J)[:, :, 0, 0]
    out = torch.empty((B, I, J, H, D), device=q.device, dtype=dt).transpose(-2, -3)
    s4 = lambda t: list(t.stride()[:4])
    P = [J, H, Jp, Jp] + s4(q) + s4(k) + s4(v) + s4(out) + [I]
    nqb = (J + nsg * bqs - 1) // (nsg * bqs)
    getattr(mpp_lib, name)(q, k, v, mb, tb, out, P, threads=(nqb * nsg * 32, I * H, B), group_size=(nsg * 32, 1, 1))
    return out

def make(dt):
    q = torch.randn(B, N, N, H, D, device=dev).transpose(-2, -3) / math.sqrt(D)
    k = torch.randn(B, N, N, H, D, device=dev).transpose(-2, -3)
    v = torch.randn(B, N, N, H, D, device=dev).transpose(-2, -3)
    tri = (2 * torch.randn(B, N, N, H, device=dev)).permute(0, 3, 1, 2).unsqueeze(-4)
    mask = torch.ones(B, N, N, device=dev); mask[:, -5:] = 0; mask[:, :, -5:] = 0
    mb = (1e9 * (mask - 1))[..., :, None, None, :]
    return [t.to(dt) for t in (q, k, v, mb, tri)]

for dtn, dt in (("f32", torch.float32), ("bf16", torch.bfloat16)):
    x = make(dt)
    ref = _attention(*[t.float() for t in x[:3]], [t.float() for t in x[3:]])
    fns = {"ref _attention": lambda: _attention(x[0], x[1], x[2], [x[3], x[4]])}
    if dt == torch.float32:
        fns["v1 (NSG4,BK32)"] = lambda: V1.tri_attention_fused(*x, cfg=("f32", 4, 32, 1))
        fns["v1 (NSG8,BK32)"] = lambda: V1.tri_attention_fused(*x, cfg=("f32", 8, 32, 1))
    fns["v2 (NSG4,BK32)"] = lambda: VV.tri_attention_fused(*x, cfg=(dtn, 4, 32, 1, 1))
    fns["v2 (NSG4,BK16)"] = lambda: VV.tri_attention_fused(*x, cfg=(dtn, 4, 16, 1, 1))
    fns["v2 (NSG4,BK16,RT2)"] = lambda: VV.tri_attention_fused(*x, cfg=(dtn, 4, 16, 2, 1))
    fns["v3 direct (NSG4,BK16,smem-free)"] = lambda: VV.tri_attention_fused(*x, cfg=("td", dtn, 4, 16, 0))
    fns["v3 direct (+simdgroup_load device)"] = lambda: VV.tri_attention_fused(*x, cfg=("td", dtn, 4, 16, 1))
    fns["v4 prefetch (NSG4,BK16)"] = lambda: VV.tri_attention_fused(*x, cfg=("tp", dtn, 4, 16, 0))
    fns["v4 prefetch+dbuf (NSG4,BK16)"] = lambda: VV.tri_attention_fused(*x, cfg=("tp", dtn, 4, 16, 1))
    fns["mpp (NSG4,BQ16/sg,BK32)"] = lambda: mpp_run(f"tm_{dtn}_4_16_32_{0 if dt == torch.float32 else 1}", 4, 16, 32, *x)
    fns["final"] = lambda: FIN.tri_attention_fused(*x)
    errs = {}
    for name, f in fns.items():
        o = f(); torch.mps.synchronize()
        errs[name] = (o.float() - ref).abs().max().item()
    res = {k: [] for k in fns}
    for _ in range(20):
        for name, f in fns.items():
            torch.mps.synchronize(); t0 = time.perf_counter(); f(); torch.mps.synchronize()
            res[name].append((time.perf_counter() - t0) * 1e3)
    print(f"\nN={N} {dtn}: median ms (min)   max_abs_err vs fp32 reference")
    for name, ts in res.items():
        print(f"  {name:38s} {statistics.median(ts):7.3f} ({min(ts):7.3f})   {errs[name]:.2e}")
