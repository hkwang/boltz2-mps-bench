"""Tile/simdgroup sweep for the fp16-output split GEMM (triangle-attention input projection, M=N^2, K=128, N=512)."""
import re, sys, time, torch
from boltz.model.layers import mps_split_gemm as S
src = S._SRC
start = src.index("// Y[M, N] = X W^T as fp16")
end = src.index("template [[host_name(\"gemm_split_h_64_64\")]]")
body = src[start:end]
prelude = src[: src.index("kernel void")]  # includes + helpers (mat)
# make simdgroup count a template parameter
body2 = body.replace("template <int BM, int BN>\nkernel void gemm_split_h(", "template <int BM, int BN, int SG>\nkernel void gemm_sh(").replace("execution_simdgroups<4>", "execution_simdgroups<SG>")
cfgs = [(64, 64, 4), (128, 64, 4), (64, 128, 4), (128, 128, 4), (32, 64, 4), (64, 32, 4), (32, 128, 4), (128, 32, 4), (128, 64, 8), (64, 128, 8), (128, 128, 8), (256, 64, 8), (64, 256, 8)]
inst = "".join(f'template [[host_name("g_{a}_{b}_{c}")]] kernel void gemm_sh<{a}, {b}, {c}>(device half*, device half*, device half*, device half*, device half*, constant long*, uint2);\n' for a, b, c in cfgs)
lib = torch.mps.compile_shader(prelude + body2 + inst)
def t(fn, reps=50):
    for _ in range(5): fn()
    torch.mps.synchronize(); t0 = time.perf_counter()
    for _ in range(reps): fn()
    torch.mps.synchronize(); return (time.perf_counter() - t0) / reps * 1e3
for Ntok in (274, 150):
    M, N, K = Ntok * Ntok, 512, 128
    xh = torch.randn(M, K, device="mps", dtype=torch.float16); w = torch.randn(N, K, device="mps", dtype=torch.float16) * .1
    ref = (xh.float() @ w.float().T)
    res = []
    for a, b, c in cfgs:
        y = torch.empty(M, N, device="mps", dtype=torch.float16)
        P = S._p([M, N, K]); P[7] = 0
        g = dict(threads=(((N + b - 1) // b) * 32 * c, (M + a - 1) // a, 1), group_size=(32 * c, 1, 1))
        f = lambda: getattr(lib, f"g_{a}_{b}_{c}")(xh, xh, w, w, y, P, **g)
        f(); err = (y.float() - ref).abs().max().item()
        res.append(f"{a}x{b}/{c}sg {t(f):.3f}" + ("" if err < 0.1 else f" ERR{err:.2g}"))
    print(f"N={Ntok}:", " | ".join(res), flush=True)
# bitwise equality across configs (random fp16 data, K=128 and K=256)
for K in (128, 256):
    M, N = 5000, 512
    xh = torch.randn(M, K, device="mps", dtype=torch.float16); w = torch.randn(N, K, device="mps", dtype=torch.float16) * .1
    outs = {}
    for a, b, c in cfgs:
        y = torch.empty(M, N, device="mps", dtype=torch.float16); P = S._p([M, N, K]); P[7] = 0
        getattr(lib, f"g_{a}_{b}_{c}")(xh, xh, w, w, y, P, threads=(((N + b - 1) // b) * 32 * c, (M + a - 1) // a, 1), group_size=(32 * c, 1, 1))
        outs[(a, b, c)] = y
    base = outs[(64, 64, 4)]
    print("K", K, "bitwise equal to 64x64/4:", {f"{a}x{b}/{c}": torch.equal(base, y) for (a, b, c), y in outs.items()})
