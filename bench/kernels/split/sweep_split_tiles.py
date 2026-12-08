"""Tile/simdgroup sweep for the split-GEMM kernels at real pairformer shapes. All configs are bitwise identical
(checked here too); only speed differs. usage: sweep_split_tiles.py <terms 1|3> <N tokens...>"""
import re, sys, time, torch
from boltz.model.layers import mps_split_gemm as S
src = S._SRC
def _sg(src, name):
    i = src.index(f"kernel void {name}(")
    t = src.rindex("template <", 0, i)
    j = src.index("\n}\n", i)
    head = src[t:i].replace("template <int BM, int BN>", "template <int BM, int BN, int SG>").replace("template <int BW, int BX>", "template <int BW, int BX, int SG>")
    return src[:t] + head + src[i:j].replace("execution_simdgroups<4>", "execution_simdgroups<SG>") + src[j:]
for _k in ("gemm_split", "gemm_split_h", "gemm_swiglu_split", "gate_in_cm", "gate_out"):
    src = _sg(src, _k)
src = re.sub(r"^template \[\[host_name.*$", "", src, flags=re.M)
src = re.sub(r"^#define INST\(BM, BN\).*?\nINST\(128, 64\)\n", "", src, flags=re.M | re.S)
src = re.sub(r"^INST\(.*$", "", src, flags=re.M)
CFGS = [(64, 64, 4), (32, 64, 4), (64, 32, 4), (32, 128, 4), (64, 128, 4), (128, 64, 4), (128, 32, 4), (128, 128, 4),
        (64, 128, 8), (128, 64, 8), (64, 256, 8), (256, 64, 8), (128, 128, 8), (32, 256, 8)]
sig = {
 "gemm_split": "device half*, device half*, device half*, device half*, device float*, device const float*, constant long*, device const float*, uint2",
 "gemm_split_h": "device half*, device half*, device half*, device half*, device half*, constant long*, uint2",
 "gemm_swiglu_split": "device half*, device half*, device half*, device half*, device half*, device half*, constant long*, uint2",
 "gate_in_cm": "device half*, device half*, device half*, device half*, device half*, device half*, device const float*, constant long*, uint2",
 "gate_out": "device half*, device half*, device half*, device half*, device half*, device half*, device float*, constant long*, device const float*, uint2",
}
inst = "".join(f'template [[host_name("{k}_{a}_{b}_{c}")]] kernel void {k}<{a}, {b}, {c}>({s});\n' for k, s in sig.items() for a, b, c in CFGS)
# the original instances are referenced nowhere else in this prototype library; tri_contract etc. keep theirs
src = src.replace('kernel void tri_contract<false, true>', 'kernel void tri_contract<false, true>')
t0 = time.perf_counter(); lib = torch.mps.compile_shader(src + inst); print(f"compile {time.perf_counter() - t0:.1f}s", flush=True)
terms = int(sys.argv[1]); Ns = [int(x) for x in sys.argv[2:]] or [274, 124]
def P(vals):
    p = list(vals) + [0] * (7 - len(vals)) + [int(terms == 3)]; return p
def timeit(fn, reps=30):
    for _ in range(4): fn()
    torch.mps.synchronize(); t0 = time.perf_counter()
    for _ in range(reps): fn()
    torch.mps.synchronize(); return (time.perf_counter() - t0) / reps * 1e3
h = dict(device="mps", dtype=torch.float16)
for N in Ns:
    R = N * N
    x = torch.randn(R, 128, **h); xl = torch.randn(R, 128, **h) * 1e-3
    w512 = torch.randn(512, 128, **h) * .1; w1024 = torch.randn(1024, 128, **h) * .1; w128x512 = torch.randn(128, 512, **h) * .05
    w256 = torch.randn(256, 128, **h) * .1; w512b = torch.randn(512, 128, **h) * .1
    x512 = torch.randn(R, 512, **h); x512l = x512 * 1e-3
    bias = torch.zeros(128, device="mps"); Rz = torch.randn(R, 128, device="mps"); mask = torch.ones(R, device="mps")
    jobs = {
      # (name, kernel, M-like, N-like for the grid, args builder)
      "tri_att in gemm_h (R x 512, K128)": ("gemm_split_h", lambda y: (x, xl, w512, w512, y, P([R, 512, 128])), (R, 512, 128, 16), "mn"),
      "transition swiglu (R x 512, K128)": ("gemm_swiglu_split", lambda y: (x, xl, w1024, w1024, y[0], y[1], P([R, 512, 128])), (R, 512, 512, 16), "mn2"),
      "transition out gemm+res (R x 128, K512)": ("gemm_split", lambda y: (x512, x512l, w128x512, w128x512, y, bias, P([R, 128, 512, 0, 0, 1]), Rz), (R, 128, 128, 32), "mn"),
      "tri_att out gemm+res (R x 128, K128)": ("gemm_split", lambda y: (x, xl, w512[:128].contiguous(), w512[:128].contiguous(), y, bias, P([R, 128, 128, 0, 0, 1]), Rz), (R, 128, 128, 32), "mn"),
      "tri_mul gate_in_cm (256 x R, K128)": ("gate_in_cm", lambda y: (x, xl, w512b, w512b, y[0], y[1], mask, P([R, 256, 128])), (R, 256, 256, 16), "cm"),
      "tri_mul gate_out (R x 128, K128)+res": ("gate_out", lambda y: (x, xl, x, xl, w256, w256, y, P([R, 128, 128, 1]), Rz), (R, 128, 128, 32), "mn"),
    }
    print(f"== N={N} terms={terms}")
    for label, (k, args, (M_, Nn, outN, _), kind) in jobs.items():
        res, outs = [], {}
        for a, b, c in CFGS:
            if kind == "cm":  # grid x over rows (BX=b), y over channels (BW=a)
                g = dict(threads=(((M_ + b - 1) // b) * 32 * c, (Nn + a - 1) // a, 1), group_size=(32 * c, 1, 1))
                y = (torch.empty(Nn, M_, **h), torch.empty(Nn, M_, **h))
            else:
                g = dict(threads=(((Nn + b - 1) // b) * 32 * c, (M_ + a - 1) // a, 1), group_size=(32 * c, 1, 1))
                y = (torch.empty(M_, Nn, **h), torch.empty(M_, Nn, **h)) if kind == "mn2" else torch.empty(M_, outN, **h) if k == "gemm_split_h" else torch.empty(M_, outN, device="mps")
            fn = getattr(lib, f"{k}_{a}_{b}_{c}")
            for t_ in (y if isinstance(y, tuple) else (y,)):
                t_.zero_()
            f = lambda: fn(*args(y), **g)
            f(); torch.mps.synchronize()
            outs[(a, b, c)] = (y[0].clone() if isinstance(y, tuple) else y.clone())
            res.append(((a, b, c), timeit(f)))
        base = outs[(64, 64, 4)]
        same = all(torch.equal(base, v) for v in outs.values())
        res.sort(key=lambda r: r[1])
        cur = dict(res)[(64, 64, 4)]
        print(f"{label:42s} cur 64x64/4 {cur:.3f} 32x128/4 {dict(res)[(32, 128, 4)]:.3f} | best " + " ".join(f"{a}x{b}/{c}={v:.3f}" for (a, b, c), v in res[:3]) + f" | bitwise {same}", flush=True)
